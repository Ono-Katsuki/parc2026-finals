#!/usr/bin/env python3
"""π₀.₅ の flow-DPO を A100 で本格的に回す。MPS 版（train_dpo_pi05.py）の 40 倍規模。

    python work/train_dpo_a100.py --steps 3000 --batch 8

## MPS 版から変える点と、その理由

| | MPS 版 | A100 版 | なぜ |
|---|---|---|---|
| batch | 2 | **8** | 1 step あたりのサンプル数が効く（300step×2=600 では動かなかった） |
| 学習範囲 | 投影ヘッド 8 本 (2.5M) | **ckpt500 と同じ 693M** | Adam 状態が MPS に乗らなかっただけの制約。A100 なら乗る |
| dtype | fp32 | **bf16 autocast** | A100 の TensorCore を使う |
| 対応づけ | 毎 step に npz を開く | **起動時に state を全部メモリに載せる** | forward が 20 倍速くなるので、I/O が支配的になる |

## 変えない点（ここを変えると実験が別物になる）

- **選好ペアの対応づけは「状態最近傍」**。これが MPS 版で唯一 0.5 から離れた要因で、
  時刻ランダムだと acc = 0.5000（+0.00σ）、状態最近傍だと 0.5433（+2.12σ）だった。
- **β = 100.0**。flow loss の差が 1e-2 スケールなので DPO 標準の 0.1 では logits がほぼ 0 になる。
- **sft_coef = 0.1** の勝ち側アンカー。負け軌跡の unlearning が共有動作を壊すのを防ぐ。
- **θ と ref の 4 forward に同一の noise / time を渡す**（差の分散を消す。呼び出し側の責務）。

## 重み距離の予算

過去の実測で **‖Δθ‖/‖θ‖ が 0.45% を超えると成功率が落ちる**（それ以下なら劣化しない）。
提出物の補間 α=0.5 が 0.0456%、mix-SFT ckpt500 が 0.0912%。
チェックポイントごとに距離を出し、**0.45% を超えたら警告する**（止めはしない。後で補間で戻せるため）。

## 出力

`--out` 以下に `ckpt_<step>/` を定期保存する。**どれを採るかは後で決める** —
MPS 版では後半 acc が前半を下回った（0.550 → 0.537）ので、最終 step が最良とは限らない。
採用は LIBERO 評価（ローカル MPS、7 カテゴリ）で決める。学習中の acc は選択基準にしない。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dpo_data_loader import Episode, build_pairs, load_episodes  # noqa: E402

# ★★ この 2 つは bf16 期に決めた値で、当時は 93% のパラメータが動かなかったため
#   **どんな値でも結果が同じだった**。fp32 master を入れて初めて過激さが表に出た。
#   実測（BETA=100 / SFT_COEF=0.1、fp32）:
#       step  25 → 勝ち軌跡の flow loss 0.55
#       step 275 → 7.20（13 倍に悪化）  ＝ 勝ちも負けも壊れ、負けがより速く壊れていた
#   acc と mean_logits は上がるので、**その 2 つだけ見ていると破綻に気づけない。**
#
#   margin≈0 での勾配倍率は対比項が BETA/2、錨（SFT 項）が SFT_COEF。
#   BETA=100 / SFT_COEF=0.1 では 50 対 0.1 で、錨が 500 分の 1 しか効かない。
BETA = float(os.environ.get("PARC_DPO_BETA", "10.0"))
SFT_COEF = float(os.environ.get("PARC_DPO_SFT", "1.0"))
DIST_BUDGET = 0.0045          # 0.45%。超えたら警告（過去の実測で劣化が始まる線）


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--policy", default=str(R / "model_weights/policy"))
    p.add_argument("--data", default=str(R / "work/dpo_data"))
    p.add_argument("--out", default=str(R / "work/dpo_a100"))
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--scope", default="expert",
                   choices=["heads", "expert"],
                   help="heads=投影ヘッドのみ(2.5M、MPS版と同じ) / expert=ckpt500 と同じ範囲(693M)")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--min-action-gap", type=float, default=0.0,
                   help="勝ちと負けの行動差（位置3軸の平均絶対値）がこの値未満のサンプルを棄却する。"
                        "0.05 で全体の約 20%% が落ちる。既定 0.0＝棄却しない")
    p.add_argument("--aug-frac", type=float, default=0.0,
                   help="観測に劣化を掛けるペアの割合。0 で無効（素の DPO）。"
                        "0.7 なら 7 割のペアで「見えない状況でも良い方を好め」を学ぶ。"
                        "勝ち側と負け側には同一の劣化を掛ける")
    p.add_argument("--mix", type=float, default=0.7,
                   help="成否ペア（成功vs失敗）を引く確率。残りは滑らかさペア（成功vs成功）。"
                        "1.0 で成否のみ、0.0 で滑らかさのみ")
    return p.parse_args()


def split_pairs(eps, pairs):
    """ペアを 2 種類に分ける。**質がまったく違うので混ぜたまま扱わない。**

    - **成否ペア**（勝ちが成功・負けが非成功）… 採点式の支配項を直接狙う。
      スコア差の中央値 0.297。ただし 61 タスクからしか取れない
      （143 タスク中 82 が 8/8 か 0/8 に飽和し、1 組も生まない）
    - **滑らかさペア**（両方とも成功）… |SPARC| で順序付けたもの。125 タスクを覆うが、
      **順序の軸が恣意的**。同一タスク内で time/jerk/SPARC/path が互いに
      「どちらが良いか」で一致する割合は 51〜55%（偶然が 50%）で、
      運営の採点式 5 項目のうち 1 項目を動かし残りはコイン投げになる。

    どちらが効くかは議論では決まらないので、**種類ごとに implicit_acc を分けて記録する**。
    滑らかさ側が 0.5 に張り付くなら --mix 1.0 に倒せばよい。
    """
    out = [(a, b) for a, b in pairs if eps[a].success and not eps[b].success]
    smo = [(a, b) for a, b in pairs if eps[a].success and eps[b].success]
    return out, smo


# ---------------------------------------------------------------- 対応づけ

class Aligner:
    """勝ち/負けエピソードを **状態最近傍** で対応づける。

    MPS 版は毎 step に `np.load` していた（forward が 47 秒だったので誤差だった）。
    A100 では forward が 1 秒台になるので、**起動時に state を全部メモリに載せる**。
    eef 位置 3 次元 × 平均 200 step × 1,700 本 ≒ 4MB。無視できる。
    """

    def __init__(self, eps: list[Episode]) -> None:
        self.xyz: list[np.ndarray] = []
        self.act: list[np.ndarray] = []
        for e in eps:
            d = np.load(e.file)
            self.xyz.append(np.ascontiguousarray(d[f"state_{e.idx}"][:, :3]))
            self.act.append(np.ascontiguousarray(d[f"action_{e.idx}"]))

    def __call__(self, win_i: int, lose_i: int, si: int) -> int:
        w, l = self.xyz[win_i], self.xyz[lose_i]
        si = min(si, len(w) - 1)
        return int(np.argmin(np.linalg.norm(l - w[si], axis=1)))

    def action_gap(self, eps, win_i: int, lose_i: int, si: int, lj: int) -> float:
        """対応づけた 2 点で、行動指令がどれだけ違うか（位置 3 軸の平均絶対値）。

        **差が無い場所での「こちらを好め」は情報を持たない。**実測では
        軌跡の進行度 5% で 0.059、55% で 0.186 と 3 倍の開きがあり、
        全サンプルの約 20% が 0.05 未満（＝ほぼ同じ指令）だった。
        そこでは logits≈0 で loss≈0.693 のまま、ランダムな勾配だけが乗る。
        """
        aw = self.act[win_i]
        al = self.act[lose_i]
        return float(np.abs(aw[min(si, len(aw) - 1)][:3]
                            - al[min(lj, len(al) - 1)][:3]).mean())

    def report(self, eps: list[Episode], pairs: list[tuple[int, int]],
               rng: random.Random, n: int = 400) -> float:
        """対応づけ後の eef 距離の中央値。**時刻ランダムなら 17.3cm、最近傍なら 2.3cm。**

        この値が跳ねていたら、収集フォーマットか state の並びが変わっている。
        """
        ds = []
        for _ in range(min(n, len(pairs))):
            a, b = pairs[rng.randrange(len(pairs))]
            si = rng.randrange(max(1, len(self.xyz[a])))
            bj = self(a, b, si)
            ds.append(float(np.linalg.norm(
                self.xyz[a][min(si, len(self.xyz[a]) - 1)] - self.xyz[b][bj])))
        return float(np.median(ds))


# ---------------------------------------------------------------- モデル

def load(path: str, dev: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    pol = PI05Policy.from_pretrained(path).to(dev)
    pre, post = make_pre_post_processors(
        pol.config, path,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})
    return pol, pre, post


def set_scope(pol, scope: str) -> tuple[int, list]:
    """学習範囲を決める。

    `heads` … 投影ヘッドのみ。MPS 版と同じで、300 step で 0.0025% しか動かなかった。
    `expert` … **行動エキスパート全体**。mix-SFT ckpt500 と同じ範囲で、比較が揃う。
               VLM 本体（PaliGemma）は凍結したまま — 言語・視覚の表現を壊さないため。
    """
    heads = ("model.action_in_proj", "model.action_out_proj",
             "model.time_mlp_in", "model.time_mlp_out")

    def keep(n: str) -> bool:
        if n.startswith(heads):
            return True
        return scope == "expert" and "gemma_expert" in n

    n_tr = 0
    for n, p in pol.named_parameters():
        p.requires_grad = bool(keep(n))
        if p.requires_grad:
            n_tr += p.numel()
    return n_tr, [p for p in pol.parameters() if p.requires_grad]


# --- 劣化を掛けた DPO（「目」と「手」を 1 つの目的関数で同時に鍛える）-----------
# 「よく見えない状況でも、うまくいく方の行動を好め」を教える。
# 損失を 2 つ足すのではなく、DPO の観測を劣化させるだけで済む。
# **劣化は物理状況を変えないので、勝ち負けの関係は劣化後も成立する**（正しい行動は変わらない）。
#
# ★ 同じペアの勝ち側と負け側には **同一の劣化（タイプも severity も）** を掛ける。
# 別々に掛けると「どちらの行動が良いか」と「どちらの画像がより壊れているか」が混ざる。
DEFAULT_MIX = [
    ("glass", 7, 0.22), ("glass", 8, 0.10), ("gaussian", 6, 0.18),
    ("gaussian", 7, 0.08), ("glass", 9, 0.08), ("glass", 5, 0.08),
    ("zoom", 6, 0.10), ("fog", 6, 0.08), ("motion", 6, 0.08),
]


def _pick_mix(rng) -> int:
    """DEFAULT_MIX から重み付きで 1 つ引く。重みは較正の実測（低下量）に概ね比例。

    ★ severity 順に重みを付けないこと。glass は sev7 が頂点で sev9 は軽い
    （画素シャッフルの iterations が 2 → 1 に減るため）。
    """
    w = [m[2] for m in DEFAULT_MIX]
    t = rng.random() * sum(w)
    c = 0.0
    for i, x in enumerate(w):
        c += x
        if t <= c:
            return i
    return len(w) - 1


def degraders():
    """劣化 5 種。**写経すると値がずれる**ので実装は必ず import する。

    `work/degradations.py` は `env_wrapper.py` からの逐語抽出で、
    元実装とビット単位で一致することを検証済み。
    """
    try:
        from degradations import (fog, gaussian_blur, glass_blur, motion_blur, zoom_blur)
    except ImportError:
        from libero.libero.envs.env_wrapper import (fog, gaussian_blur, glass_blur,
                                                    motion_blur, zoom_blur)
    return {"motion": motion_blur, "gaussian": gaussian_blur, "zoom": zoom_blur,
            "fog": fog, "glass": glass_blur}


def _quat2axisangle(q) -> np.ndarray:
    """policy_server.py:quat2axisangle と同一。(x, y, z, w) → axis-angle (3,)。

    ★ 以前は `st[3:6]`（＝quat の先頭 3 成分）をそのまま入れていた。
    正規化統計は axis-angle 側で作られている（mean[3]=2.97≒π）ため、
    quat[:3] を入れると **正規化後に第 4 次元が −6.0σ で張り付き、
    256bin 離散化で bin0 に潰れる**（実測: |z|>3 が 100%）。
    その次元の情報が死んだ状態で学習しても、本番（axis-angle）へは転移しない。
    """
    q = np.asarray(q, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


# ★ 配線について。ここは全サンプル "fixed"（image=正面 / image2=手首）で学習する。
#   提出物の既定 AUTOFIX は **クリーン画像では旧配線**（empty_camera_0=正面 / image=手首）
#   を使うため、そのまま配備すると 7 カテゴリ中 6 つが「学習が見ていない入力割り当て」になる。
#   バッチ内でサンプルごとにキーを変えることはできない（欠損マスクはキーの有無で決まる）ので、
#   **この重みを配備するときは PARC_IMGFIX=1（常時 fixed）にして学習と揃えること。**
#   ローカル実測では fixed も auto も合計 57.4% で同値なので、揃える代償は無い。


def make_batch(eps, picks, pre, dev, degs=None, specs=None):
    """specs は picks と同じ長さの (劣化タイプ, severity) または None の並び。"""
    from PIL import Image
    imgs1, imgs2, states, acts, tasks = [], [], [], [], []
    for j, (ei, si) in enumerate(picks):
        d = eps[ei].load_step(si)
        if degs and specs and specs[j] is not None:
            ty, sv = specs[j]
            # 劣化は正面画像のみ。手首は環境側でも常にクリーン（env_wrapper.py:290,308）
            d = dict(d, front=np.asarray(degs[ty](Image.fromarray(d["front"]), severity=sv),
                                         dtype=np.uint8))
        # 収集時と同じ前処理（180 度回転 → CHW → [0,1]）。ここを揃えないと分布がずれる
        imgs1.append(np.transpose(d["front"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        imgs2.append(np.transpose(d["wrist"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        st = d["state"]
        # st は [pos(3), quat(4), gripper(2)] の 9 次元。回転は axis-angle に直す
        states.append(np.concatenate(
            [st[:3], _quat2axisangle(st[3:7]), st[7:9]]).astype(np.float32))
        a = d["action"]
        if len(a) < 50:
            a = np.concatenate([a, np.repeat(a[-1:], 50 - len(a), axis=0)])
        acts.append(a.astype(np.float32))
        tasks.append(eps[ei].instruction)
    b = {"observation.images.image": torch.as_tensor(np.stack(imgs1)),
         "observation.images.image2": torch.as_tensor(np.stack(imgs2)),
         "observation.state": torch.as_tensor(np.stack(states)),
         "action": torch.as_tensor(np.stack(acts)),
         "task": tasks}
    b = pre(b)
    return {k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in b.items()}


def flow_loss(pol, batch, noise, tm):
    """`PI05Policy.forward` は noise/time を内部で引くので `model.forward` を直に呼ぶ。"""
    images, img_masks = pol._preprocess_images(batch)  # noqa: SLF001
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    losses = pol.model.forward(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                               batch[OBS_LANGUAGE_ATTENTION_MASK],
                               pol.prepare_action(batch), noise, tm)
    dim = pol.config.output_features["action"].shape[0]
    return losses[:, :, :dim].mean(dim=[1, 2])       # (B,) per-sample


# ---------------------------------------------------------------- 距離

def weight_distance(pol, base: dict[str, torch.Tensor]) -> tuple[float, int]:
    num = den = 0.0
    changed = 0
    with torch.no_grad():
        for n, p in pol.named_parameters():
            b = base.get(n)
            if b is None:
                continue
            d = (p.detach().float().cpu() - b).pow(2).sum().item()
            num += d
            den += b.pow(2).sum().item()
            if d > 0:
                changed += 1
    return math.sqrt(num / den), changed


def main() -> int:
    a = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        print("★ CUDA が無い。A100 用の設定のまま CPU で回すと終わらない", file=sys.stderr)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    eps = load_episodes(Path(a.data))
    pairs = build_pairs(eps)
    if not pairs:
        raise SystemExit("★ 選好ペアが 0 組")
    # 劣化を掛ける場合だけ実装を読む（素の DPO では skimage/wand を要求しない）
    degs = degraders() if a.aug_frac > 0 else None
    if degs:
        print(f"劣化を掛ける DPO: {a.aug_frac:.0%} のペアに適用"
              "（勝ち側と負け側には同一の劣化）")
        for ty, sv, w in sorted(DEFAULT_MIX, key=lambda x: -x[2]):
            print(f"    {ty:9s} sev{sv:<2d} {w:5.0%}")

    P_OUT, P_SMO = split_pairs(eps, pairs)

    # ★★ PARC_PAIR=collision: 「どちらも done に到達し、片方だけ衝突した」ペアだけを使う。
    #
    #   既定（成功 vs 失敗）には **長さの交絡**がある。成功は done で打ち切られるので短く、
    #   失敗は 300 步まで走る。実測で勝ち 144 步 / 負け 219 步 = +52%。
    #   つまり「勝ちを好め」が実質「決然と速く動け」を教えていた。
    #   実際 ckpt_1000 は歩数 −8.1% / jerk −16.5% になり、採点式で重い成功率と衝突率は悪化した。
    #
    #   さらに score() は失敗も衝突も 0 を返すので、
    #   「完遂したが物に触れた」と「そもそもできなかった」が同じ扱いになる。
    #   **いちばん欲しい信号（経路の違い）を目的関数が捨てていた。**
    #
    #   done どうしで揃えると勝ち 120 步 / 負け 132 步 = +10% まで交絡が落ち、
    #   残る違いはほぼ「何かに触れたかどうか」になる。1,196 組 / 39 タスク。
    if os.environ.get("PARC_PAIR") == "collision":
        def _done(e):
            return e.steps < 300
        by_task: dict[str, list[int]] = {}
        for i, e in enumerate(eps):
            by_task.setdefault(e.task, []).append(i)
        P_OUT = [(w, l) for idxs in by_task.values()
                 for w in idxs if _done(eps[w]) and not eps[w].collided
                 for l in idxs if _done(eps[l]) and eps[l].collided]
        P_SMO = []
        sw = np.mean([eps[w].steps for w, _ in P_OUT]) if P_OUT else 0
        sl = np.mean([eps[l].steps for _, l in P_OUT]) if P_OUT else 0
        print(f"★ PARC_PAIR=collision: 完遂どうしのペアだけを使う {len(P_OUT):,} 組 / "
              f"{len(set(eps[x].task for x, _ in P_OUT))} タスク")
        print(f"   歩数 勝ち {sw:.0f} / 負け {sl:.0f}（差 {(sl/max(sw,1)-1)*100:+.0f}%。"
              f"既定のペアは +52% で、これが「速くなれ」を教えていた）")

    print(f"エピソード {len(eps)} / タスク {len(set(e.task for e in eps))} / 選好ペア {len(pairs)} 組")
    print(f"  成否ペア   {len(P_OUT):6,d} 組 / {len(set(eps[x].task for x, _ in P_OUT))} タスク")
    print(f"  滑らかさ   {len(P_SMO):6,d} 組 / {len(set(eps[x].task for x, _ in P_SMO))} タスク")
    if not P_OUT and a.mix > 0:
        raise SystemExit("★ 成否ペアが 0 組なのに --mix > 0")
    if not P_SMO and a.mix < 1:
        print("  ※ 滑らかさペアが 0 組なので --mix を 1.0 に上げる")
        a.mix = 1.0
    n_use = round(a.steps * a.batch * a.mix)
    print(f"  --mix {a.mix}: 成否 {n_use:,} / 滑らかさ {a.steps*a.batch-n_use:,} サンプル"
          f"（成否の再利用 {n_use/max(len(P_OUT),1):.1f} 回 / "
          f"滑らかさ {(a.steps*a.batch-n_use)/max(len(P_SMO),1):.1f} 回）")

    print("state をメモリに載せて対応づけを準備中…")
    align = Aligner(eps)
    med = align.report(eps, pairs, random.Random(a.seed))
    print(f"  対応づけ後の eef 距離 中央値 {med*100:.1f}cm "
          f"（時刻ランダムなら 17.3cm、最近傍なら 2.3cm が既知値）")
    if med > 0.05:
        print("★ 5cm を超えている。収集フォーマットか state の並びを疑うこと", file=sys.stderr)

    print("方策と参照モデルを読み込み中（各 7.5GB）…")
    pol, pre, _ = load(a.policy, dev)
    ref, _, _ = load(a.policy, dev)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    pol.train()

    n_tr, trainable = set_scope(pol, a.scope)
    print(f"学習範囲 {a.scope}: {n_tr/1e6:.1f}M パラメータ / device={dev}")

    # ★★ fp32 master copy。**これが無いと学習が起きない。**
    #   PI05Policy.from_pretrained(...).to(dev) は gemma_expert を bfloat16 のまま返す。
    #   bf16 は仮数 8bit しかなく、1 ULP 未満の更新は AdamW の step で丸め捨てられる。
    #   実測（過去の DPO/SFT チェックポイント）: **93% のパラメータが一度も動いていなかった**。
    #   20 サンプルの過学習テストでは勾配が大きく ULP を越えるので通ってしまい、検出できない。
    #   計算自体は下の autocast で bf16 のまま行うので、速度はほとんど落ちない。
    n_up = 0
    for prm in trainable:
        if prm.dtype != torch.float32:
            prm.data = prm.data.float()
            n_up += prm.numel()
    print(f"★ fp32 master: {n_up/1e6:.1f}M パラメータを fp32 に上げた"
          f"（0 なら既に fp32。bf16 のままだと 93% が動かない）")

    # 距離を測る基準（学習前の重みを CPU に退避）。fp32 化の**後**に取ること。
    base = {n: p.detach().float().cpu().clone() for n, p in pol.named_parameters()
            if p.requires_grad}

    opt = torch.optim.AdamW(trainable, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)))
    cs, mad = pol.config.chunk_size, pol.config.max_action_dim
    mlog = out / "metrics.jsonl"
    acc_s = loss_s = lg_s = 0.0
    lw_s = lwr_s = ll_s = llr_s = 0.0     # 勝ち／負けの flow loss（参照モデルぶんも）
    ka_n = ks_n = 0            # 種類ごとの累計（学習全体を通した正答率を見る）
    ka_s = ks_s = 0.0
    n_reject = 0               # --min-action-gap で引き直した回数
    t0 = time.time()

    for step in range(1, a.steps + 1):
        # ★ 種類ごとに引く。一様に引くと、恣意的な軸の滑らかさペアが半分を占める
        kinds = [rng.random() < a.mix for _ in range(a.batch)]
        sel = [(P_OUT if k else P_SMO)[rng.randrange(len(P_OUT if k else P_SMO))]
               for k in kinds]
        wpicks, lpicks = [], []
        for x, y in sel:
            # 行動差が閾値未満なら引き直す（--min-action-gap > 0 のときだけ）。
            # 情報を持たないサンプルを外すのが目的。上限を切って無限ループを防ぐ
            for _try in range(20):
                si = rng.randrange(max(1, eps[x].steps))
                lj = align(x, y, si)
                if a.min_action_gap <= 0 or \
                        align.action_gap(eps, x, y, si, lj) >= a.min_action_gap:
                    break
                n_reject += 1
            wpicks.append((x, si))
            lpicks.append((y, lj))                  # ★ 状態最近傍で揃える
        # ★ ペアごとに 1 つの劣化を選び、勝ち側と負け側の両方に同じものを掛ける
        specs = None
        if a.aug_frac > 0:
            specs = []
            for _ in range(a.batch):
                if rng.random() < a.aug_frac:
                    ty, sv, _w = DEFAULT_MIX[_pick_mix(rng)]
                    specs.append((ty, sv))
                else:
                    specs.append(None)
        wb = make_batch(eps, wpicks, pre, dev, degs, specs)
        lb = make_batch(eps, lpicks, pre, dev, degs, specs)

        # ★ θ と ref で同一の noise / time を共有する
        nz_w = torch.randn(a.batch, cs, mad, device=dev)
        nz_l = torch.randn(a.batch, cs, mad, device=dev)
        tm_w = pol.model.sample_time(a.batch, dev)
        tm_l = pol.model.sample_time(a.batch, dev)

        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda"
               else contextlib.nullcontext())
        with ctx:
            lw_t = flow_loss(pol, wb, nz_w, tm_w)
            ll_t = flow_loss(pol, lb, nz_l, tm_l)
            with torch.no_grad():
                lw_r = flow_loss(ref, wb, nz_w, tm_w)
                ll_r = flow_loss(ref, lb, nz_l, tm_l)
        # 損失は fp32 で計算する（差の差が 1e-2 スケールなので bf16 では潰れる）
        margin = (ll_t.float() - ll_r.float()) - (lw_t.float() - lw_r.float())
        logits = BETA * margin
        loss = -F.logsigmoid(logits).mean() + SFT_COEF * lw_t.float().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        loss_s += float(loss); lg_s += float(logits.mean())
        acc_s += float((logits > 0).float().mean())
        # ★★ 勝ち軌跡そのものの再現性。**これが上がったら破綻している。**
        #   DPO は「勝ちも負けも壊れ、負けがより速く壊れる」形で失敗しうる。
        #   そのとき acc と mean_logits は上がるので、その 2 つでは検出できない。
        #   参照モデル比 (lw_t - lw_r) が正に振れたら、良い軌跡を再現できなくなっている。
        lw_s += float(lw_t.float().mean()); lwr_s += float(lw_r.float().mean())
        ll_s += float(ll_t.float().mean()); llr_s += float(ll_r.float().mean())
        # ★ 種類ごとの正答を別々に貯める。滑らかさ側が 0.5 に張り付くなら --mix 1.0 に倒す
        hit = (logits > 0).float().tolist()
        for k, h in zip(kinds, hit):
            if k:
                ka_n += 1; ka_s += h
            else:
                ks_n += 1; ks_s += h
        if step % a.log_every == 0:
            info = {"step": step, "loss": loss_s / a.log_every,
                    "implicit_acc": acc_s / a.log_every,
                    "acc_outcome": ka_s / ka_n if ka_n else None,
                    "acc_smooth": ks_s / ks_n if ks_n else None,
                    "n_outcome": ka_n, "n_smooth": ks_n,
                    "mean_logits": lg_s / a.log_every,
                    # 勝ち／負けの flow loss と、参照モデルとの差
                    "win_loss": lw_s / a.log_every,
                    "win_vs_ref": (lw_s - lwr_s) / a.log_every,
                    "lose_vs_ref": (ll_s - llr_s) / a.log_every,
                    "n_samples": step * a.batch,
                    "lr": sched.get_last_lr()[0],
                    "sec_per_step": (time.time() - t0) / step}
            loss_s = acc_s = lg_s = 0.0
            lw_s = lwr_s = ll_s = llr_s = 0.0
            with mlog.open("a") as f:
                f.write(json.dumps(info) + "\n")
            ao = f"{info['acc_outcome']:.3f}" if info['acc_outcome'] is not None else "--"
            asm = f"{info['acc_smooth']:.3f}" if info['acc_smooth'] is not None else "--"
            warn = " ★勝ち軌跡が壊れている" if info["win_vs_ref"] > 0.05 else ""
            print(f"[dpo] {step}/{a.steps} loss={info['loss']:.4f} "
                  f"acc={info['implicit_acc']:.3f} (成否 {ao}) "
                  f"logits={info['mean_logits']:+.2f} "
                  f"勝ち{info['win_loss']:.3f} 参照比 勝ち{info['win_vs_ref']:+.3f}"
                  f"/負け{info['lose_vs_ref']:+.3f} "
                  f"{info['sec_per_step']:.2f}秒/step{warn}", flush=True)

        if step % a.save_every == 0 or step == a.steps:
            d, ch = weight_distance(pol, base)
            ck = out / f"ckpt_{step}"
            pol.save_pretrained(str(ck))
            flag = "  ★ 予算 0.45% 超過" if d > DIST_BUDGET else ""
            print(f"保存: {ck}  ‖Δθ‖/‖θ‖ = {d*100:.4f}%  変化 {ch} テンソル{flag}",
                  flush=True)
            with (out / "checkpoints.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "dist": d, "changed": ch,
                                    "path": str(ck)}) + "\n")

    print(f"\n完了 {a.steps} step / {a.steps*a.batch} サンプル / "
          f"{(time.time()-t0)/3600:.2f} 時間")
    print("採用は LIBERO 評価（ローカル MPS、7 カテゴリ）で決める。acc では決めない。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

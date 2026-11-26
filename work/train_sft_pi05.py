#!/usr/bin/env python3
"""π₀.₅ を自分の成功ロールアウトで追加学習する（MPS・GPU 費用ゼロ）。

    python work/train_sft_pi05.py --bench 20                      # 所要時間の測定だけ
    python work/train_sft_pi05.py --steps 1000 --lr 2.5e-5 --surface expert

`train_dpo_pi05.py` から派生。**参照モデルを読まない**のが最大の違いで、
7.5GB 浮くぶん学習対象を広げられる（DPO は 2 つ読むため投影ヘッドに絞る必要があった）。
損失は flow matching の velocity MSE そのもの。選好ではなく模倣なので勝ち負けの対比は要らない。

## 仮説
「教師が得意な領域をさらに強めれば、より良い教師データが作れる」。
評価するのは**π₀.₅ 自身のスコアではなく、それが生成するデータの質**（収集成功率・jerk・歩留まり）。
前回 RS-SFT が 0.762 → 0.594 で失敗したときは教師自身のスコアを見ていた。目的が違う。

## 踏まないこと
- **bf16 のまま AdamW に渡さない。**更新量が仮数の分解能を下回り、大半が動かないまま
  loss だけ下がる（OFT で 7 連敗した原因）。学習対象は必ず fp32 に上げる
- **評価タスクと学習タスクを交わらせない。**--holdout でタスク単位に分ける
  （エピソード単位で分けると同じタスクが両側に出る）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1",
                  TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dpo_data_loader import Episode, load_episodes, load_training_episodes  # noqa: E402

# 学習対象の面。DPO では 693M の Adam 状態が乗らず投影ヘッドに絞っていたが、
# 参照モデルが無い SFT では expert も乗る（これは未検証の条件）。
SURFACES = {
    "heads": ("model.action_in_proj", "model.action_out_proj",
              "model.time_mlp_in", "model.time_mlp_out"),
    "expert": ("model.action_in_proj", "model.action_out_proj",
               "model.time_mlp_in", "model.time_mlp_out",
               "model.paligemma_with_expert.gemma_expert"),
    # expert 全学習 + PaliGemma(視覚塔+VLM)の注意射影に LoRA。
    # base起点で視覚適応まで学ばせるための面。LoRA は fp32 なので
    # bf16 凍結の罠(update < 仮数分解能)を踏まない。
    "expert_vislora": ("model.action_in_proj", "model.action_out_proj",
                       "model.time_mlp_in", "model.time_mlp_out",
                       "model.paligemma_with_expert.gemma_expert"),
    # ★ 09/29 全パラメータ(openpi の LIBERO レシピはフル微調整)。Mac(24GB)では乗らない: 3B × (fp32 4 + Adam 8 + 勾配 4) ≈ 48GB。
    #   Pod(RTX PRO 6000 96GB / A100 80GB)専用。保存前に bf16 へ戻す(gemma_expert は bf16 でないと動かない)。
    "full": ("",),
}


def is_trainable(name: str, surface: str) -> bool:
    """面の規則。"full" は全パラメータ。"""
    return surface == "full" or name.startswith(SURFACES[surface])


class LoRALinear(__import__("torch").nn.Module):
    """依存無しの手書き LoRA。y = base(x) + B(Ax)·α/r。A/B は fp32。"""
    def __init__(self, base, r=16, alpha=32):
        import torch, torch.nn as nn, math
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.zeros(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
    @property
    def weight(self):   # modeling 側の .weight.dtype 等の参照を素通しする
        return self.base.weight
    @property
    def bias(self):
        return self.base.bias
    def forward(self, x):
        y = self.base(x)
        d = (x.to(self.A.dtype) @ self.A.T) @ self.B.T
        return y + d.to(y.dtype) * self.scale


def inject_lora(pol, r=16, alpha=32):
    """PaliGemma(視覚塔+LM)の注意射影 Linear を LoRA で包む。gemma_expert は対象外。"""
    import torch.nn as nn
    tgt = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj")
    n_hit = 0
    root = pol.model.paligemma_with_expert.paligemma
    for name, mod in list(root.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in tgt and isinstance(mod, nn.Linear):
            parent = root
            for part in name.split(".")[:-1]:
                parent = getattr(parent, part)
            setattr(parent, leaf, LoRALinear(mod, r=r, alpha=alpha))
            n_hit += 1
    return n_hit


def merge_lora(pol):
    """LoRA を base 重みへ焼き込み、素の Linear に戻す（peft 保存の罠を踏まない）。"""
    import torch, torch.nn as nn
    n = 0
    def _walk(parent):
        nonlocal n
        for name, mod in list(parent.named_children()):
            if isinstance(mod, LoRALinear):
                with torch.no_grad():
                    dw = (mod.B @ mod.A) * mod.scale
                    mod.base.weight.data = (mod.base.weight.data.float()
                                            + dw.to(mod.base.weight.device)).to(mod.base.weight.dtype)
                setattr(parent, name, mod.base)
                n += 1
            else:
                _walk(mod)
    _walk(pol)
    return n


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.environ.get(
        "PARC_POLICY", str(R / "work/mps_pi05/model_weights/policy")))
    p.add_argument("--data", default=str(R / "work/pool_pi05"))
    p.add_argument("--labels", default=str(R / "work/pool_labels.csv"))
    p.add_argument("--out", default=str(R / "work/sft_pi05"))
    p.add_argument("--surface", choices=sorted(SURFACES), default="heads")
    p.add_argument("--lr", type=float, default=2.5e-5,
                   help="openpi の π₀.₅ LIBERO レシピのピーク値。未検証のまま捨てていた条件")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=0,
                   help="N step ごとに学習した層を上書き保存する（長時間走向け）")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260818)
    p.add_argument("--bench", type=int, default=0, help="N step で止めて秒/step だけ出す")
    p.add_argument("--category", default="", help="例 'Robot Initial States'。空なら全部")
    p.add_argument("--difficulty", default="", help="例 '4,5'。空なら全部")
    p.add_argument("--smooth-top", type=float, default=0.0,
                   help="タスク層別で滑らかさ上位の割合だけ残す。0 なら選抜しない")
    p.add_argument("--boundary-stride", type=int, default=10,
                   help="★ 教師が再推論した境界だけからサンプルする。収集時のチャンク長と揃える"
                        "（π₀.₅ のローカル収集は 10）。1 にすると全ステップから引くが、"
                        "その場合サンプルの 90%% は『新しい観測に最大9ステップ前の行動』の組になり、"
                        "体系的に遅れた方策を学習する。OFT 側の CHUNK_STRIDE と同じ論点")
    p.add_argument("--beta2", type=float, default=0.95,
                   help="π₀.₅ 公式 preset の値（configuration_pi05.py）。torch 既定の 0.999 ではない")
    p.add_argument("--warmup-frac", type=float, default=0.033,
                   help="公式は 30,000 step に対し warmup 1,000（＝3.3%%）。step 数に比例させる。"
                        "0 にすると定数 LR（従来の挙動）")
    p.add_argument("--no-cosine", action="store_true",
                   help="cosine 減衰を掛けない。既定は公式に合わせて掛ける")
    p.add_argument("--no-mask-pad", action="store_true",
                   help="末尾の水増し（50本に満たないぶん最後の行動を繰り返す）を損失から除外しない。"
                        "既定では除外する。境界サンプルの33.9%%が水増しを含み、"
                        "ターゲット要素の16.8%%が『完了後もその姿勢を維持しろ』という合成値になるため")
    p.add_argument("--exec-weight", type=float, default=1.0,
                   help="推論で実際に実行される先頭 CHUNK_EXEC=10 本に掛ける重み。"
                        "既定 1.0 は一様（従来）。**位置10〜49 は再推論で捨てられるのに損失の76.2%%を"
                        "占めている。**水増しマスクが外すのは18.6%%で、しかもその大半は"
                        "この捨てる側にある（先頭10本の中の水増しは3.3%%しかない）。"
                        "0 にはしない：事前学習は50本一様の flow matching なので、"
                        "尾を切ると目的関数が事前分布から外れて静かに壊れる恐れがある")
    p.add_argument("--exec-len", type=int, default=10,
                   help="実行される本数。収集時の CHUNK_EXEC と一致させる")
    p.add_argument("--state-rot", choices=["axisangle", "quat3"], default="axisangle",
                   help="state の回転規約。本番サーバは axisangle（既定）。"
                        "quat3 は過去の掃引との比較再現用")
    p.add_argument("--holdout", type=int, default=40,
                   help="評価用に取り置くタスク数。学習からは完全に外す")
    p.add_argument("--holdout-file", default=str(R / "work/evalcfg/sft_holdout.txt"),
                   help="★ 掃引の全条件で同じ holdout を使うためのファイル。"
                        "存在すればこれを使い、無ければ新たに選んで書き出す。"
                        "条件ごとに引き直すと run 間で評価セットが変わり比較できなくなる")
    p.add_argument("--save-full", action="store_true",
                   help="評価に回すため 7.5GB の完全な形で保存する（既定は学習した層のみ）")
    return p.parse_args()


def build_index(labels_csv: Path) -> dict[str, dict]:
    """npz のファイル名 → ラベル（難易度・カテゴリ）。build_labels.py の出力を読む。"""
    if not labels_csv.exists():
        print(f"★ ラベル CSV が無い: {labels_csv}\n  先に python work/build_labels.py を実行すること")
        raise SystemExit(1)
    return {r["file"]: r for r in csv.DictReader(labels_csv.open())}


def select(eps: list[Episode], idx: dict[str, dict], a: argparse.Namespace,
           rng: random.Random) -> tuple[list[Episode], list[str]]:
    """成功エピソードだけを、条件で絞って返す。返り値は (学習用, holdout の task_id)。"""
    diffs = {d.strip() for d in a.difficulty.split(",") if d.strip()}
    keep, by_task = [], {}
    for e in eps:
        if not e.success:
            continue
        L = idx.get(Path(e.file).name)
        if L is None:
            # ★ 09/29 配合ディレクトリ(symlink 名 pool__file.npz)はラベル CSV に無い → エピソード自身のラベルで代用
            L = {"task_id": e.task, "category": e.category, "difficulty_level": ""}
        if a.category and L["category"] != a.category:
            continue
        if diffs and L["difficulty_level"] not in diffs:
            continue
        keep.append(e); by_task.setdefault(L["task_id"], []).append(e)

    # ★ タスク単位で holdout を切る。エピソード単位だと同じタスクが両側に出て評価が甘くなる
    hf = Path(a.holdout_file)
    if hf.exists():
        hold = {l.strip() for l in hf.read_text().splitlines() if l.strip()}
    else:
        tasks = sorted(by_task)
        rng.shuffle(tasks)
        hold = set(tasks[:a.holdout])
        hf.parent.mkdir(parents=True, exist_ok=True)
        hf.write_text("\n".join(sorted(hold)) + "\n")
        print(f"holdout を新規作成: {hf}")
    keep = [e for e in keep if idx.get(Path(e.file).name, {"task_id": e.task})["task_id"] not in hold]

    if a.smooth_top and 0 < a.smooth_top < 1:
        # タスクごとに上位を取る。全体で切ると簡単なタスクばかり残る（前回の失敗）
        sel = []
        for t, group in by_task.items():
            if t in hold:
                continue
            g = sorted(group, key=lambda e: (e.jerk if e.jerk == e.jerk else 1e9))
            sel += g[:max(1, int(len(g) * a.smooth_top))]
        keep = sel
    return keep, sorted(hold)


STATE_ROT = "axisangle"   # main() が --state-rot で上書きする


def _quat2axisangle(q):
    """collect_dpo.py:104 と同一実装（xyzw）。"""
    import math
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3, np.float32)
    return (np.asarray(q[:3], np.float32) * 2.0 * math.acos(w) / den).astype(np.float32)


def make_batch(eps: list[Episode], picks, pre, dev):
    imgs1, imgs2, states, acts, tasks, valid = [], [], [], [], [], []
    for ei, si in picks:
        e = eps[ei]
        d = e.load_step(si)
        imgs1.append(np.transpose(d["front"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        imgs2.append(np.transpose(d["wrist"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        st = d["state"]
        # ★ 監査 P0-2: 本番サーバ(build_state)は axisangle。quat3 で学習すると
        #   本番でだけ規約がずれ、ローカルでは構造的に見えない。既定を本番に合わせる
        if STATE_ROT == "axisangle":
            rot = _quat2axisangle(st[3:7])
        else:
            rot = st[3:6]
        states.append(np.concatenate([st[:3], rot, st[7:9]]).astype(np.float32))
        a = d["action"]
        n_real = min(len(a), 50)
        if len(a) < 50:
            a = np.concatenate([a, np.repeat(a[-1:], 50 - len(a), axis=0)])
        acts.append(a.astype(np.float32))
        v = np.zeros(50, np.float32); v[:n_real] = 1.0
        valid.append(v)
        tasks.append(e.instruction)
    b = {"observation.images.image": torch.as_tensor(np.stack(imgs1)),
         "observation.images.image2": torch.as_tensor(np.stack(imgs2)),
         "observation.state": torch.as_tensor(np.stack(states)),
         "action": torch.as_tensor(np.stack(acts)),
         "task": tasks}
    b = pre(b)
    out = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    # ★ 正規化の後に付ける。pre() に渡すと未知キーで落ちる
    out["_valid"] = torch.as_tensor(np.stack(valid)).to(dev)
    return out


def flow_loss(pol, batch, noise, tm, mask_pad: bool = True,
              exec_weight: float = 1.0, exec_len: int = 10):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    images, img_masks = pol._preprocess_images(batch)  # noqa: SLF001
    actions = pol.prepare_action(batch)
    losses = pol.model.forward(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                               batch[OBS_LANGUAGE_ATTENTION_MASK], actions, noise, tm)
    dim = pol.config.output_features["action"].shape[0]
    per = losses[:, :, :dim]
    v = batch.get("_valid")
    w = v if (mask_pad and v is not None) else torch.ones(
        per.shape[0], per.shape[1], device=per.device, dtype=per.dtype)
    if exec_weight != 1.0:
        # ★ 実行される先頭 exec_len 本だけ重みを変える。捨てられる尾は残す（切らない）
        ew = torch.ones(per.shape[1], device=per.device, dtype=per.dtype)
        ew[:exec_len] = exec_weight
        w = w * ew[None, :]
    w = w[:, :, None]
    # 重みの総和で割り直す。マスクや重みで本数が変わっても loss の尺度が動かない
    return (per * w).sum(dim=[1, 2]) / (w.sum(dim=[1, 2]) * dim).clamp(min=1e-6)


def main() -> int:
    a = parse()
    global STATE_ROT
    STATE_ROT = a.state_rot
    print(f"state 規約: {STATE_ROT}（本番サーバは axisangle）", flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    idx = build_index(Path(a.labels))
    eps = load_training_episodes(Path(a.data), default_stride=0)   # 配合(GROUPS.json)ならグループ別 stride、平らなプールなら --boundary-stride
    if (Path(a.data) / "GROUPS.json").is_file():
        from collections import Counter as _C
        print("配合ディレクトリ: stride 別本数", dict(_C(e.stride for e in eps)), flush=True)
    keep, hold = select(eps, idx, a, rng)
    pos = {id(e): i for i, e in enumerate(eps)}
    print(f"成功 {sum(1 for e in eps if e.success):,} 本 → 条件で {len(keep):,} 本"
          f"（holdout {len(hold)} タスクは除外済み）", flush=True)
    if not keep:
        raise SystemExit("★ 学習データが 0 本。条件を緩めること")
    (out / "holdout_tasks.txt").write_text("\n".join(hold) + "\n")

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    print("方策を読み込み中（7.5GB。参照モデルは読まない）…", flush=True)
    pol = PI05Policy.from_pretrained(a.policy).to(dev)
    pre, _ = make_pre_post_processors(
        pol.config, a.policy,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})

    n_tr = 0
    dtypes = set()
    for n, p in pol.named_parameters():
        p.requires_grad = is_trainable(n, a.surface)
        if p.requires_grad:
            dtypes.add(str(p.dtype))
            # ★ fp32 に上げる。bf16 のままだと更新量が仮数の分解能を下回って動かない
            if p.dtype != torch.float32:
                p.data = p.data.float()
            n_tr += p.numel()
    if a.surface == "expert_vislora":
        _nl = inject_lora(pol, r=16, alpha=32)
        _np = 0
        for n, p in pol.named_parameters():
            if n.endswith(".A") or n.endswith(".B"):
                p.requires_grad = True
                _np += p.numel()
        pol.to(dev)   # LoRA パラメータをデバイスへ
        n_tr += _np
        print(f"LoRA 注入: {_nl} 層 / {_np/1e6:.1f}M パラメータ (fp32)")
    pol.train()
    trainable = [p for p in pol.parameters() if p.requires_grad]
    print(f"学習対象 {a.surface}: {n_tr/1e6:.1f}M（元の dtype {sorted(dtypes)}）"
          f" / device={dev} / lr={a.lr}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, a.beta2))
    # ★ 公式は warmup + cosine。定数 LR は「Adam 状態が冷えた初期に最大 LR を当てる」ことになり、
    #   実効的な総更新量も公式の約2倍になる（監査で指摘）。
    n_warm = int(max(0, a.warmup_frac) * (a.bench or a.steps))
    def lr_at(step: int) -> float:
        if n_warm and step <= n_warm:
            return step / max(1, n_warm)
        if a.no_cosine:
            return 1.0
        import math
        prog = (step - n_warm) / max(1, (a.bench or a.steps) - n_warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    print(f"  betas=(0.9, {a.beta2}) / warmup {n_warm} step / "
          f"{'定数' if a.no_cosine else 'cosine 減衰'}", flush=True)

    cs, mad = pol.config.chunk_size, pol.config.max_action_dim
    steps = a.bench or a.steps
    mlog = out / "metrics.jsonl"
    t0, run = time.time(), 0.0
    for step in range(1, steps + 1):
        picks = []
        for _ in range(a.batch):
            e = keep[rng.randrange(len(keep))]
            n = max(1, e.steps)
            bs = e.stride if e.stride > 0 else max(1, a.boundary_stride)   # ★ 配合ならエピソード自身の収集チャンク長
            # 境界（t=0, bs, 2bs, …）だけを引く。ここだけが「その観測から計算された行動」
            si = min(rng.randrange((n + bs - 1) // bs) * bs, n - 1) if bs > 1 else rng.randrange(n)
            picks.append((pos[id(e)], si))
        b = make_batch(eps, picks, pre, dev)
        nz = torch.randn(a.batch, cs, mad, device=dev)
        tm = pol.model.sample_time(a.batch, dev)

        loss = flow_loss(pol, b, nz, tm, mask_pad=not a.no_mask_pad,
                         exec_weight=a.exec_weight, exec_len=a.exec_len).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1 and os.environ.get("PARC_LORA_PROBE") == "1":
            _pa = _pe = None
            for _n, _p in pol.named_parameters():
                if _pa is None and _n.endswith(".B"): _pa = (_n, _p)
                if _pe is None and "gemma_expert.model.layers.0" in _n and _p.requires_grad: _pe = (_n, _p)
                if _pa and _pe: break
            for _n, _p in (x for x in (_pa, _pe) if x):
                _g = None if _p.grad is None else float(_p.grad.abs().mean())
                print(f"  [勾配プローブ] {_n[-58:]} = {_g}")
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); sched.step()
        run += float(loss.detach())

        if step % 10 == 0 or step == steps:
            sec = (time.time() - t0) / step
            info = {"step": step, "loss": run / min(10, step), "sec_per_step": round(sec, 2)}
            run = 0.0
            with mlog.open("a") as f:
                f.write(json.dumps(info) + "\n")
            info["lr"] = round(sched.get_last_lr()[0], 9)
            print(f"[sft] {step}/{steps} loss={info['loss']:.4f} lr={info['lr']:.2e} {sec:.1f}秒/step "
                  f"残り {(steps-step)*sec/60:.0f}分", flush=True)

        # ★ 途中保存。expert 面は 35秒/step で 1,000 step が約 10 時間になる。
        #   最後にしか書かないと、中断で全損する。同じファイルに上書きして容量も抑える。
        if a.save_every and step % a.save_every == 0 and not a.bench:
            tmp = out / "trained_params.partial.pt"
            _cast = (lambda q: q.detach().to(torch.bfloat16).cpu()) if a.surface == "full" else (lambda q: q.detach().cpu())   # full は 12GB → 6GB
            torch.save({n: _cast(q) for n, q in pol.named_parameters()
                        if q.requires_grad}, tmp)
            (out / "partial_step.txt").write_text(str(step))
            print(f"  途中保存 step={step} → {tmp.name}", flush=True)

    if a.bench:
        sec = (time.time() - t0) / steps
        print(f"\n★ ベンチ完了 {sec:.2f}秒/step → 1,000 step で {sec*1000/60:.0f}分 "
              f"/ 3,000 step で {sec*3000/3600:.1f}時間", flush=True)
        return 0

    cfg = {k: v for k, v in vars(a).items()}
    cfg["n_train_ep"] = len(keep); cfg["n_trainable"] = n_tr
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    if a.surface == "full" and not a.save_full:
        print("★ full 面は --save-full が必須(学習した層 = 全部なので差分保存に意味が無い)。checkpoint を書く")
        a.save_full = True
    if a.save_full:
        if a.surface == "expert_vislora":
            _nm = merge_lora(pol)
            print(f"LoRA を焼き込み: {_nm} 層（保存は素の Linear 構造）")
        if a.surface == "full":
            for _n, _p in pol.named_parameters():
                _p.data = _p.data.to(torch.bfloat16)
            print("full: 全パラメータを bf16 に戻して保存(ベースと同じ dtype)")
        ck = out / "checkpoint"
        pol.save_pretrained(str(ck))
        # ★ save_pretrained は config.json と model.safetensors しか書かない。
        #   前処理器の設定（policy_preprocessor.json / 正規化統計の safetensors 等）が
        #   無いと make_pre_post_processors が ProcessorMigrationError で落ち、
        #   **評価が 1 分で異常終了する**。正規化は変えていないのでベースのものをそのまま使う。
        import shutil
        copied = []
        for f in sorted(Path(a.policy).iterdir()):
            if f.is_file() and not (ck / f.name).exists():
                shutil.copy2(f, ck / f.name); copied.append(f.name)
        print(f"保存: {ck}（7.5GB。評価後に消すこと）")
        print(f"  ベースから補完 {len(copied)} ファイル: {', '.join(copied)}")
    else:
        torch.save({n: p.detach().cpu() for n, p in pol.named_parameters() if p.requires_grad},
                   out / "trained_params.pt")
        print(f"保存: {out/'trained_params.pt'}（学習した層のみ）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

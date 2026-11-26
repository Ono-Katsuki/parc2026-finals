#!/usr/bin/env python3
"""劣化耐性のオーグメント SFT。自前の成功軌跡に、学習時その場で劣化を掛ける。

    python work/train_aug_sft.py --steps 2000 --batch 8 --lr 5e-6
    python work/train_aug_sft.py --vision-lora 16      # 視覚エンコーダも動かす

## なぜ DPO ではなくこれが「目」の道具なのか

DPO は対比からしか学べない。**劣化タスクは 13 個中 10 個が飽和（0/n か n/n）でペア 0 組**、
glass blur は 2 タスクとも 0 組だった。**100% 失敗する場面には対比が無い。**

オーグメント SFT は違う。**成功した clean 軌跡の画像を後から劣化させ、
「劣化画像 → そのとき成功した行動」を教師にする。**
方策がその severity で一度も成功していなくても、正解が手元にある。

## なぜ事前生成しないのか

劣化コストは最悪 143ms/枚（glass sev2）。DataLoader ワーカー 8 並列で 56 枚/秒になり、
A100 の 1 step（数秒）に隠れる。事前生成すると 13 万フレーム分のディスクと転送が要り、
**severity を固定で焼き付ける**ことになる。その場で掛ければ毎回振り直せる。

## 劣化の混合比は較正の実測に従う

47 条件・6 素タスクの層化ロールアウトで測った「低下量」:

    glass sev7  −47pt / gaussian sev6 −31pt / glass sev9 −19pt
    glass sev5  − 9pt / fog sev6      − 8pt / zoom sev6  − 6pt / motion sev6 −0pt

**危険な条件に寄せるが、無害な条件も混ぜる**（そこを壊さないため）。
**severity は破壊量と単調でない** — glass は sev7 が頂点で sev9 は軽い
（`glass_blur` の画素シャッフル iterations が sev7=2 → sev9=1 に減るため）。
番号順に重みを付けてはいけない。

## clean アンカー

劣化画像だけで学習すると clean 性能が落ちうる。既定で **30% は劣化なし**にする。

## 視覚エンコーダを開けるか

**過去 2 回の追加学習はどちらも PaliGemma を完全凍結していた**（`TRAIN_PREFIXES` は
gemma_expert のみ）。つまり「劣化画像を見せながら目は一切変えず、行動側だけで補償させる」
構成で、**「目」の施策は一度も試されていない。**
`--vision-lora R` で視覚エンコーダに LoRA を挿す。全開は Adam 状態 36GB で A100 40GB に載らない。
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

os.environ.setdefault("MAGICK_HOME", "/opt/homebrew/opt/imagemagick")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R / "work"))
sys.path.insert(0, str(Path.home() / "dev/LIBERO-plus"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from dpo_data_loader import load_episodes  # noqa: E402

DIST_BUDGET = 0.0045       # 0.45%。超えたら警告（過去の実測で劣化が始まる線）

# (劣化タイプ, severity, 重み)。重みは較正の低下量に概ね比例させ、無害側も残す。
# ★ severity 順に重みを付けないこと。glass は sev7 が頂点で sev9 は軽い。
DEFAULT_MIX = [
    ("glass", 7, 0.22), ("glass", 8, 0.10), ("gaussian", 6, 0.18),
    ("gaussian", 7, 0.08), ("glass", 9, 0.08), ("glass", 5, 0.08),
    ("zoom", 6, 0.10), ("fog", 6, 0.08), ("motion", 6, 0.08),
]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-6,
                   help="過去の失敗は 2.5e-5。既定はその 1/5")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--clean-frac", type=float, default=0.30,
                   help="劣化を掛けない割合。clean 性能を守るアンカー")
    p.add_argument("--vision-lora", type=int, default=0,
                   help="視覚エンコーダに挿す LoRA のランク。0 で凍結（過去 2 回と同じ）")
    p.add_argument("--seed", type=int, default=20260811)
    p.add_argument("--policy", default=str(R / "model_weights/policy"))
    p.add_argument("--data", default=str(R / "work/dpo_data"))
    p.add_argument("--out", default=str(R / "work/aug_sft"))
    p.add_argument("--accum", type=int, default=1,
                   help="勾配累積。batch×accum が実効バッチ（既定の batch 8 に合わせる）")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


def degraders():
    """劣化 5 種。**写経すると値がずれる**ので実装は必ず import する。

    既定は `work/degradations.py`（`env_wrapper.py` からの逐語抽出。
    元実装とビット単位で一致することを検証済み）。
    **`env_wrapper.py` は robosuite と libero を module レベルで import するため、
    学習専用 VM に持ち込むとシミュレータ一式が要る。**抽出版はそれを避ける。

    **環境と同じく PIL.Image を渡す**（`env_wrapper.py:303`）。
    `motion_blur` は `x.save()` を呼ぶので ndarray では落ちる。
    また motion_blur だけ wand(ImageMagick) が要り、無いと 1 タイプだけ静かに落ちる。
    """
    try:
        from degradations import (fog, gaussian_blur, glass_blur, motion_blur, zoom_blur)
    except ImportError:
        from libero.libero.envs.env_wrapper import (fog, gaussian_blur, glass_blur,
                                                    motion_blur, zoom_blur)
    return {"motion": motion_blur, "gaussian": gaussian_blur, "zoom": zoom_blur,
            "fog": fog, "glass": glass_blur}


def load(path: str, dev: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    pol = PI05Policy.from_pretrained(path).to(dev)
    pre, _ = make_pre_post_processors(
        pol.config, path,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})
    return pol, pre


def set_scope(pol, vision_lora: int):
    """学習範囲を決める。既定は gemma_expert + 投影ヘッド（過去 2 回と同じ範囲）。

    `--vision-lora R > 0` のとき、視覚エンコーダに LoRA を挿して**目も動かす**。
    """
    heads = ("model.action_in_proj", "model.action_out_proj",
             "model.time_mlp_in", "model.time_mlp_out")
    for n, p in pol.named_parameters():
        p.requires_grad = n.startswith(heads) or "gemma_expert" in n
    n_lora = 0
    if vision_lora > 0:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise SystemExit("★ --vision-lora には peft が要る: pip install peft")
        vt = pol.model.paligemma_with_expert.paligemma.model.vision_tower
        cfg = LoraConfig(r=vision_lora, lora_alpha=vision_lora * 2, lora_dropout=0.0,
                         bias="none", target_modules=["q_proj", "v_proj"])
        pol.model.paligemma_with_expert.paligemma.model.vision_tower = get_peft_model(vt, cfg)
        for n, p in pol.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
                n_lora += p.numel()
    tr = [p for p in pol.parameters() if p.requires_grad]
    return sum(p.numel() for p in tr), n_lora, tr


def make_batch(eps, picks, degs, mix, clean_frac, pre, dev, rng):
    """(エピソード, ステップ) の並びから、劣化を掛けたバッチを作る。

    **劣化は正面画像にのみ掛ける。**手首カメラは環境側でも常にクリーン
    （`env_wrapper.py:290,308`）。ここを揃えないと評価時と分布がずれる。
    """
    imgs1, imgs2, states, acts, tasks, kinds = [], [], [], [], [], []
    w = np.array([m[2] for m in mix], dtype=float)
    w /= w.sum()
    for e, si in picks:
        d = e.load_step(si)
        front = d["front"]
        if rng.random() >= clean_frac:
            ty, sv, _ = mix[int(rng.choice(len(mix), p=w))]
            front = np.asarray(degs[ty](Image.fromarray(front), severity=sv),
                               dtype=np.uint8)
            kinds.append(f"{ty}{sv}")
        else:
            kinds.append("clean")
        # 収集時と同じ前処理（180 度回転 → CHW → [0,1]）
        imgs1.append(np.transpose(front[::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        imgs2.append(np.transpose(d["wrist"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        st = d["state"]
        states.append(np.concatenate([st[:3], st[3:6], st[7:9]]).astype(np.float32))
        a = d["action"]
        if len(a) < 50:
            a = np.concatenate([a, np.repeat(a[-1:], 50 - len(a), axis=0)])
        acts.append(a.astype(np.float32))
        tasks.append(e.instruction)
    b = {"observation.images.image": torch.as_tensor(np.stack(imgs1)),
         "observation.images.image2": torch.as_tensor(np.stack(imgs2)),
         "observation.state": torch.as_tensor(np.stack(states)),
         "action": torch.as_tensor(np.stack(acts)),
         "task": tasks}
    b = pre(b)
    return ({k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
             for k, v in b.items()}, kinds)


def weight_distance(pol, base: dict) -> tuple[float, int]:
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
    return math.sqrt(num / den) if den else 0.0, changed


def main() -> int:
    a = parse()
    dev = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    prng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 成功かつ非衝突の軌跡だけを教師にする。**劣化していない素材を使う**
    # （既に劣化しているタスクに重ねると severity が制御できない）
    eps = [e for e in load_episodes(Path(a.data))
           if e.success and not e.collided and "_noise_" not in e.task]
    if not eps:
        raise SystemExit("★ 教師になる成功エピソードが無い")
    print(f"教師 {len(eps)} 本 / {len(set(e.task for e in eps))} タスク / device={dev}")
    print(f"劣化の混合比（較正の低下量に概ね比例。clean {a.clean_frac:.0%} を混ぜる）:")
    for ty, sv, w in a_mix_sorted(DEFAULT_MIX):
        print(f"    {ty:9s} sev{sv:<2d} {w:5.0%}")

    degs = degraders()
    pol, pre = load(a.policy, dev)
    n_tr, n_lora, trainable = set_scope(pol, a.vision_lora)
    pol.train()
    print(f"学習パラメータ {n_tr/1e6:.1f}M"
          + (f"（うち視覚 LoRA {n_lora/1e6:.2f}M）" if n_lora else "（視覚エンコーダは凍結）"))
    if not a.vision_lora:
        print("  ※ 過去 2 回の追加学習と同じ範囲。"
              "「目」を直すなら --vision-lora を付けること")

    # ★★ 学習可能パラメータを fp32 に上げる（fp32 master copy）。
    #
    # `PI05Policy.from_pretrained` は gemma_expert を **bfloat16 のまま**返す
    # （modeling_pi05.py:407-428）。そこに AdamW を直接掛けると、
    # bf16 の仮数 8bit では **1 ULP 未満の更新が丸め捨てられる**。
    #
    # 実測（過去の ckpt を base と比較、gemma_expert 代表40テンソル）:
    #   dpo_ckpt1000  93.1% がビット単位で不変  移動0.165%  −1.2pt
    #   aug_ckpt2000  92.9% が不変              移動0.518%  −3.9pt
    # 動いた 3.6% は **|w| が小さい要素に偏り**、1回の更新が中央値 8.6 ULP
    # （相対 3.4%）という過大な跳びになっていた。
    # → 実効学習率が桁で狂い、一部の重みだけが過大に動く状態だった。
    #
    # 過去 8 回の追加学習はすべてこの状態で行われている。
    # 文献: arXiv:2010.06192（最近傍丸めが小さい更新を打ち消す）、
    #       PyTorch AMP docs（autocast 使用時にモデルを .bfloat16() するなと明記）
    n_up = 0
    for prm in trainable:
        if prm.dtype != torch.float32:
            prm.data = prm.data.float()
            n_up += prm.numel()
    print(f"★ fp32 に上げた学習可能パラメータ {n_up/1e6:.1f}M", flush=True)

    base = {n: p.detach().float().cpu().clone() for n, p in pol.named_parameters()
            if p.requires_grad}
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)))
    mlog = out / "metrics.jsonl"
    loss_s = 0.0
    t0 = time.time()

    for step in range(1, a.steps + 1):
        picks = []
        for _ in range(a.batch):
            e = eps[prng.randrange(len(eps))]
            picks.append((e, prng.randrange(max(1, e.steps))))
        batch, kinds = make_batch(eps, picks, degs, DEFAULT_MIX,
                                  a.clean_frac, pre, dev, rng)
        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda"
               else contextlib.nullcontext())
        with ctx:
            loss, _ = pol.forward(batch)
        # ★ 勾配累積。MPS のメモリ制約で batch を 8→2 に下げたため、
        #   そのままだと実効バッチが 1/4 になり勾配が極端にノイジーになる。
        #   累積で実効バッチを既定（8）に戻す。
        (loss.float() / a.accum).backward()
        if step % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        loss_s += float(loss)
        if step % a.log_every == 0:
            info = {"step": step, "loss": loss_s / a.log_every,
                    "lr": sched.get_last_lr()[0], "n_samples": step * a.batch,
                    "sec_per_step": (time.time() - t0) / step}
            loss_s = 0.0
            with mlog.open("a") as f:
                f.write(json.dumps(info) + "\n")
            print(f"[aug] {step}/{a.steps} loss={info['loss']:.4f} "
                  f"lr={info['lr']:.2e} {info['sec_per_step']:.2f}秒/step", flush=True)

        if step % a.save_every == 0 or step == a.steps:
            d, ch = weight_distance(pol, base)
            ck = out / f"ckpt_{step}"
            pol.save_pretrained(str(ck))
            # ★ save_pretrained はモデルしか保存しない。
            # 前処理・後処理の設定と**正規化統計**をベースからコピーしないと、
            # 評価時に make_pre_post_processors が統計を見つけられず既定値に落ち、
            # **静かに壊れる**（正規化統計は学習していないので base のままが正しい）。
            import shutil
            for f in ("policy_preprocessor.json", "policy_postprocessor.json",
                      "policy_preprocessor_step_2_normalizer_processor.safetensors",
                      "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
                src = Path(a.policy) / f
                if src.exists():
                    shutil.copy(src, ck / f)
            flag = "  ★ 予算 0.45% 超過" if d > DIST_BUDGET else ""
            print(f"保存: {ck}  ‖Δθ‖/‖θ‖ = {d*100:.4f}%  変化 {ch} テンソル{flag}",
                  flush=True)

    print(f"\n完了 {a.steps} step / {a.steps*a.batch} サンプル / "
          f"{(time.time()-t0)/3600:.2f} 時間")
    print("★ 評価は 7 カテゴリで取ること。全部落ちる＝手続きの問題、"
          "一部だけ動く＝狙いの問題。全体平均だけ見ると読み分けられない。")
    return 0


def a_mix_sorted(mix):
    return sorted(mix, key=lambda x: -x[2])


if __name__ == "__main__":
    sys.exit(main())

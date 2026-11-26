#!/usr/bin/env python3
"""π₀.₅ の flow-DPO を Mac の MPS で回す（GPU 費用ゼロ）。

    venv/bin/python work/train_dpo_pi05.py [steps=300]

損失は SmolVLA_RL の `src/post_train/dpo_loss.py` をそのまま写す:

    logits = β · [(L_l^θ − L_l^ref) − (L_w^θ − L_w^ref)]
    L      = −E[log σ(logits)] + sft_coef · L_w^θ

flow matching は厳密な log-likelihood が出ないので velocity MSE を −log π の代理に使う
（Diffusion-DPO の ELBO サロゲート）。**β=100 は必須** — flow loss の差が 1e-2 スケールなので
DPO 標準の 0.1 では logits がほぼ 0 になり全く学習しない。

**θ と reference の 4 forward には同一の noise / time を与える**（差の分散を消す）。
`PI05Policy.forward` は noise/time を内部で引くので、`model.forward` を直に呼ぶ。

LoRA を使わず、参照モデルは**同じ重みをもう 1 つ読む**方式にした。
π₀.₅ は 7.5GB なので 2 つで 15GB、M4 Pro の 26GB に収まる。
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1",
                  TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_CACHE="/tmp/mpsw/model_weights/hf_cache",
                  HF_HOME="/tmp/mpsw/model_weights/hf_cache")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dpo_data_loader import Episode, align_step, build_pairs, load_episodes  # noqa: E402

POLICY = "/tmp/mpsw/model_weights/policy"
OUT = R / "work/dpo_out"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
LR = 5e-6
BETA = 100.0          # SmolVLA_RL と同じ。flow loss 差が 1e-2 スケールなので大きく要る
SFT_COEF = 0.1        # 勝ち側アンカー（負け軌跡の unlearning が共有動作を壊すのを防ぐ）
BATCH = 2             # ペア数/step。MPS のメモリに合わせる
SEED = 20260810
LOG_EVERY = 10
# 学習対象。ckpt500 と同じ範囲だと 693M で Adam 状態が乗らないので、投影ヘッドに絞る。
TRAIN_PREFIXES = ("model.action_in_proj", "model.action_out_proj",
                  "model.time_mlp_in", "model.time_mlp_out")


def load(dev: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    pol = PI05Policy.from_pretrained(POLICY).to(dev)
    pre, post = make_pre_post_processors(
        pol.config, POLICY,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})
    return pol, pre, post


def make_batch(eps: list[Episode], picks: list[tuple[int, int]], pre, dev, torch):
    """(エピソード idx, ステップ idx) の並びから、方策に渡すバッチを作る。"""
    imgs1, imgs2, states, acts, tasks = [], [], [], [], []
    for ei, si in picks:
        e = eps[ei]
        d = e.load_step(si)      # 1 枚だけ復号する（load() は 230 枚全部を展開する）
        # 収集時と同じ前処理（180 度回転 → CHW → [0,1]）
        imgs1.append(np.transpose(d["front"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        imgs2.append(np.transpose(d["wrist"][::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0)
        st = d["state"]
        states.append(np.concatenate([st[:3], st[3:6], st[7:9]]).astype(np.float32))
        # 行動チャンク: si から 50 本。足りなければ最後を繰り返す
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
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def flow_loss(pol, batch, noise, tm):
    """PI05Policy.forward は noise/time を内部で引くので model.forward を直に呼ぶ。"""
    images, img_masks = pol._preprocess_images(batch)  # noqa: SLF001
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    tokens = batch[OBS_LANGUAGE_TOKENS]
    masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = pol.prepare_action(batch)
    losses = pol.model.forward(images, img_masks, tokens, masks, actions, noise, tm)
    dim = pol.config.output_features["action"].shape[0]
    return losses[:, :, :dim].mean(dim=[1, 2])       # (B,) per-sample


def main() -> int:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED); rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    eps = load_episodes(R / "work/dpo_data")
    pairs = build_pairs(eps)
    n_ss = sum(1 for a, b in pairs if eps[a].success and eps[b].success)
    print(f"エピソード {len(eps)} / 選好ペア {len(pairs)} 組"
          f"（成功vs成功 {n_ss} / 成功vs失敗 {len(pairs)-n_ss}）")
    if not pairs:
        raise SystemExit("★ ペアが 0 組。収集を増やすこと")

    print("方策と参照モデルを読み込み中（各 7.5GB）…")
    pol, pre, _ = load(dev)
    ref, _, _ = load(dev)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()

    n_tr = 0
    for n, p in pol.named_parameters():
        p.requires_grad = n.startswith(TRAIN_PREFIXES)
        if p.requires_grad:
            n_tr += p.numel()
    pol.train()
    trainable = [p for p in pol.parameters() if p.requires_grad]
    print(f"学習パラメータ {n_tr/1e6:.2f}M / device={dev}")
    opt = torch.optim.AdamW(trainable, lr=LR)

    cs, mad = pol.config.chunk_size, pol.config.max_action_dim
    mlog = OUT / "metrics.jsonl"
    acc_s = loss_s = lg_s = 0.0
    t0 = time.time()
    for step in range(1, STEPS + 1):
        sel = [pairs[rng.randrange(len(pairs))] for _ in range(BATCH)]
        # ★ 勝ち側でステップを選び、負け側は**最も状態が近いステップ**に対応づける。
        # 独立に引くと eef 距離が中央値 17.3cm 離れ、別の場面を比べることになる。
        wpicks, lpicks = [], []
        for a, b in sel:
            si = rng.randrange(max(1, eps[a].steps))
            wpicks.append((a, si))
            lpicks.append((b, align_step(eps, a, b, si)))
        wb = make_batch(eps, wpicks, pre, dev, torch)
        lb = make_batch(eps, lpicks, pre, dev, torch)

        # ★ θ と ref で同一の noise / time を共有する（差の分散を消す）
        nz_w = torch.randn(BATCH, cs, mad, device=dev)
        nz_l = torch.randn(BATCH, cs, mad, device=dev)
        tm_w = pol.model.sample_time(BATCH, dev)
        tm_l = pol.model.sample_time(BATCH, dev)

        lw_t = flow_loss(pol, wb, nz_w, tm_w)
        ll_t = flow_loss(pol, lb, nz_l, tm_l)
        with torch.no_grad():
            lw_r = flow_loss(ref, wb, nz_w, tm_w)
            ll_r = flow_loss(ref, lb, nz_l, tm_l)

        margin = (ll_t - ll_r) - (lw_t - lw_r)
        logits = BETA * margin
        dpo = -F.logsigmoid(logits).mean()
        loss = dpo + SFT_COEF * lw_t.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        loss_s += float(loss); lg_s += float(logits.mean())
        acc_s += float((logits > 0).float().mean())
        if step % LOG_EVERY == 0:
            info = {"step": step, "loss": loss_s / LOG_EVERY,
                    "implicit_acc": acc_s / LOG_EVERY, "mean_logits": lg_s / LOG_EVERY,
                    "sec_per_step": (time.time() - t0) / step}
            loss_s = acc_s = lg_s = 0.0
            with mlog.open("a") as f:
                f.write(json.dumps(info) + "\n")
            print(f"[dpo] {step}/{STEPS} loss={info['loss']:.4f} "
                  f"acc={info['implicit_acc']:.2f} logits={info['mean_logits']:+.2f} "
                  f"{info['sec_per_step']:.1f}秒/step", flush=True)

    ck = OUT / "checkpoint"
    ck.mkdir(parents=True, exist_ok=True)
    pol.save_pretrained(str(ck))
    print(f"\n保存: {ck}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

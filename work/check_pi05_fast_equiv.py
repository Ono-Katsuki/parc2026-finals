#!/usr/bin/env python3
"""joint 経路 と prefix-KV-cache 経路 の等価性を CPU の極小 π₀.₅ で確かめる。

本物の 7.5GB は読まない（MPS 学習が走っている間はメモリが無い）。
get_gemma_config と PaliGemma/expert のクラスを差し替えて、
**実機と同じ配線・同じ head_dim・同じマスク構築**のまま層数と語彙だけ縮めた模型を作る。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1",
                  TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

R = Path("/Users/USER/dev/PARC2026_pre")
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))

import torch  # noqa: E402

import lerobot.policies.pi05.modeling_pi05 as M  # noqa: E402

PALI_DEPTH = int(os.environ.get("PALI_DEPTH", "2"))
PALI_MLP = int(os.environ.get("PALI_MLP", "256"))
EXP_W = int(os.environ.get("EXP_W", "64"))
EXP_MLP = int(os.environ.get("EXP_MLP", "128"))
EXP_DEPTH = int(os.environ.get("EXP_DEPTH", str(PALI_DEPTH)))
CHUNK = int(os.environ.get("CHUNK", "8"))
TOKLEN = int(os.environ.get("TOKLEN", "12"))
IMRES = int(os.environ.get("IMRES", "112"))
DTYPE = os.environ.get("DTYPE", "float32")
FREEZE_PALI = os.environ.get("FREEZE_PALI", "0") == "1"

# ── 1. 縮小した gemma config ───────────────────────────────────────────────
_orig_cfg = M.get_gemma_config


def tiny_cfg(variant):
    if variant == "gemma_2b":      # prefix 側。width は projection_dim と一致必須なので 2048 のまま
        return M.GemmaConfig(width=2048, depth=PALI_DEPTH, mlp_dim=PALI_MLP,
                             num_heads=8, num_kv_heads=1, head_dim=256)
    return M.GemmaConfig(width=EXP_W, depth=EXP_DEPTH, mlp_dim=EXP_MLP,
                         num_heads=8, num_kv_heads=1, head_dim=256)


M.get_gemma_config = tiny_cfg

# ── 2. 語彙と視覚塔を縮める ────────────────────────────────────────────────
_orig_pali = M.PaliGemmaForConditionalGenerationWithPiGemma
_orig_exp = M.PiGemmaForCausalLM


def tiny_pali(config):
    config._vocab_size = 512
    config.image_token_index = 511
    config.text_config.vocab_size = 512
    config.vision_config.hidden_size = 32
    config.vision_config.num_hidden_layers = 1
    config.vision_config.num_attention_heads = 2
    config.vision_config.intermediate_size = 64
    return _orig_pali(config)


def tiny_exp(config):
    config.vocab_size = 512
    return _orig_exp(config)


M.PaliGemmaForConditionalGenerationWithPiGemma = tiny_pali
M.PiGemmaForCausalLM = tiny_exp

from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402

import train_sft_pi05_fast as F  # noqa: E402


class FakePolicy:
    """PI05Policy のうち fast 版が触る面だけを持つ最小の器。"""

    def __init__(self, model, config, adim):
        self.model, self.config, self._adim = model, config, adim

    def prepare_action(self, batch):
        return M.pad_vector(batch["action"], self.config.max_action_dim)


def build(seed=0, dtype=DTYPE):
    torch.manual_seed(seed)
    cfg = PI05Config(dtype=dtype, chunk_size=CHUNK, max_action_dim=32, n_action_steps=CHUNK,
                     tokenizer_max_length=TOKLEN, image_resolution=(IMRES, IMRES))
    model = M.PI05Pytorch(cfg)
    model.train()
    if FREEZE_PALI:
        # 本番の --surface expert と同じ面。paligemma を凍結し、expert は fp32 に上げる
        for n, q in model.named_parameters():
            q.requires_grad = n.startswith(("action_in_proj", "action_out_proj",
                                            "time_mlp_in", "time_mlp_out",
                                            "paligemma_with_expert.gemma_expert"))
            if q.requires_grad and q.dtype != torch.float32:
                q.data = q.data.float()

    class _Feat:
        shape = (7,)

    cfg.output_features = {"action": _Feat()}
    return FakePolicy(model, cfg, 7)


def make_inputs(pol, b=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    cs, mad = pol.config.chunk_size, pol.config.max_action_dim
    imgs = [torch.rand(b, 3, IMRES, IMRES, generator=g) * 2 - 1 for _ in range(2)]
    img_masks = [torch.ones(b, dtype=torch.bool) for _ in range(2)]
    tok = torch.randint(0, 400, (b, pol.config.tokenizer_max_length), generator=g)
    tmask = torch.ones(b, pol.config.tokenizer_max_length, dtype=torch.bool)
    tmask[:, -3:] = False                      # 末尾に padding を作る（位置 ID の検査になる）
    act = torch.randn(b, cs, mad, generator=g)
    noise = torch.randn(b, cs, mad, generator=g)
    tm = torch.rand(b, generator=g) * 0.998 + 0.001
    valid = torch.ones(b, cs)
    valid[0, -2:] = 0.0  # noqa                        # 水増しマスクも通す
    batch = {"action": act, "_valid": valid,
             "observation.language.tokens": tok,
             "observation.language.attention_mask": tmask}
    return batch, imgs, img_masks, noise, tm


def main():
    b = 2
    pol = build()
    batch, imgs, img_masks, noise, tm = make_inputs(pol, b)
    m = pol.model
    n_par = sum(p.numel() for p in m.parameters())
    print(f"極小モデル: {n_par/1e6:.1f}M params / device=cpu / "
          f"pali depth={PALI_DEPTH} width=2048 / expert width={EXP_W}")

    # _preprocess_images は Policy 側なので差し替える（両経路で同じ値を返す）
    pol._preprocess_images = lambda _b: (imgs, img_masks)

    dim = 7
    kw = dict(mask_pad=True, exec_weight=2.0, exec_len=3)

    # ---- A: 既存経路 -------------------------------------------------------
    m.zero_grad(set_to_none=True)
    t = time.time()
    la = F.flow_loss(pol, batch, noise, tm, **kw)
    ta = time.time() - t
    la.mean().backward()
    ga = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    # ---- B: prefix KV キャッシュ経路 (k=1) ----------------------------------
    m.zero_grad(set_to_none=True)
    t = time.time()
    lb = F.flow_loss_cached(pol, batch, noise, tm, k=1, suffix_dtype="fp32", **kw)
    tb = time.time() - t
    lb.mean().backward()
    gb = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    print("\n── 損失（1 本ずつ） ──")
    print("  joint :", [f"{v:.10f}" for v in la.tolist()])
    print("  cached:", [f"{v:.10f}" for v in lb.tolist()])
    d = (la - lb).abs().max().item()
    rel = d / max(1e-12, la.abs().max().item())
    print(f"  最大絶対差 {d:.3e} / 相対 {rel:.3e}  → "
          f"{'一致 (<1e-3)' if rel < 1e-3 else '★不一致'}")
    print(f"  ビット一致: {torch.equal(la, lb)}")

    print("\n── 勾配 ──")
    print(f"  勾配が付いたパラメータ数: joint {len(ga)} / cached {len(gb)}")
    only_a = sorted(set(ga) - set(gb))
    only_b = sorted(set(gb) - set(ga))
    if only_a or only_b:
        print(f"  ★片方にしか勾配が無い: joint のみ {only_a[:5]} / cached のみ {only_b[:5]}")
    worst, wn = 0.0, ""
    for n in sorted(set(ga) & set(gb)):
        s = max(ga[n].abs().max().item(), 1e-12)
        r = (ga[n] - gb[n]).abs().max().item() / s
        if r > worst:
            worst, wn = r, n
    print(f"  勾配の最大相対差 {worst:.3e}（{wn}）")
    keys = [k for k in ga if "gemma_expert.model.layers.0.self_attn.q_proj" in k]
    print(f"  expert 層0 q_proj の勾配ノルム: joint {ga[keys[0]].norm():.6f} / "
          f"cached {gb[keys[0]].norm():.6f}")
    print(f"\n  参考: 1 回あたり joint {ta*1000:.0f}ms / cached {tb*1000:.0f}ms（極小モデル）")

    # ---- C: k>1 が k 本の独立サンプルの平均になっているか --------------------
    m.zero_grad(set_to_none=True)
    k = 3
    g2 = torch.Generator().manual_seed(7)
    cs, mad = pol.config.chunk_size, pol.config.max_action_dim
    nz = torch.randn(b * k, cs, mad, generator=g2)
    tk = torch.rand(b * k, generator=g2) * 0.998 + 0.001
    lk = F.flow_loss_cached(pol, batch, nz, tk, k=k, suffix_dtype="fp32", **kw)
    # 同じ (noise,time) を 1 本ずつ joint 経路に流し直す
    singles = []
    for j in range(b * k):
        obs = j // k
        one = {kk: (vv[obs:obs + 1] if torch.is_tensor(vv) else vv) for kk, vv in batch.items()}
        pol._preprocess_images = lambda _b, o=obs: ([im[o:o + 1] for im in imgs],
                                                    [mm[o:o + 1] for mm in img_masks])
        singles.append(F.flow_loss(pol, one, nz[j:j + 1], tk[j:j + 1], **kw)[0])
    pol._preprocess_images = lambda _b: (imgs, img_masks)
    s = torch.stack(singles)
    print("\n── k=3（1 観測 3 ノイズ） ──")
    print("  cached:", [f"{v:.8f}" for v in lk.tolist()])
    print("  joint :", [f"{v:.8f}" for v in s.tolist()])
    dk = (lk - s).abs().max().item()
    print(f"  最大絶対差 {dk:.3e} → {'一致' if dk / max(1e-12, s.abs().max()) < 1e-3 else '★不一致'}")

    # ---- D: prefix / expert の所要時間の内訳 -------------------------------
    print("\n── 内訳（極小モデル・CPU。MPS の値ではない） ──")
    for kk in (1, 2, 4, 8):
        nzk = torch.randn(b * kk, cs, mad, generator=torch.Generator().manual_seed(3))
        tmk = torch.rand(b * kk, generator=torch.Generator().manual_seed(4)) * 0.99 + 0.001
        m.zero_grad(set_to_none=True)
        t = time.time()
        pkv, ppad = F.prefix_prefill(pol, batch, "fp32")
        tp = time.time() - t
        t = time.time()
        F.flow_loss_cached(pol, batch, nzk, tmk, k=kk, suffix_dtype="fp32",
                           pkv=pkv, prefix_pad=ppad, **kw).mean().backward()
        te = time.time() - t
        print(f"  k={kk}: prefix {tp*1000:7.1f}ms / expert(前進+後進) {te*1000:7.1f}ms "
              f"/ 合計 {(tp+te)*1000:7.1f}ms / flow サンプル {b*kk} 本")
    return 0


if __name__ == "__main__":
    sys.exit(main())

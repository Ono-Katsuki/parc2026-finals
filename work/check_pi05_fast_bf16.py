#!/usr/bin/env python3
"""実機と同じ dtype 配置（PaliGemma bf16 / expert fp32）で cached 経路が CPU で通るか。"""
import os
os.environ["FREEZE_PALI"] = "1"
os.environ["DTYPE"] = "bfloat16"
import torch
import check_pi05_fast_equiv as C

pol = C.build()
batch, imgs, img_masks, noise, tm = C.make_inputs(pol, 2)
pol._preprocess_images = lambda _b: (imgs, img_masks)
m = pol.model
dt = {n: str(p.dtype) for n, p in m.named_parameters()}
print("PaliGemma LM q_proj:", dt["paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight"])
print("expert     q_proj:", dt["paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight"])

for sd in ("auto", "fp32"):
    m.zero_grad(set_to_none=True)
    try:
        l = C.F.flow_loss_cached(pol, batch, noise, tm, 1,
                                 suffix_dtype=sd, mask_pad=True)
        l.mean().backward()
        g = m.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.grad
        print(f"  suffix-dtype={sd:5s}: loss={[round(v,6) for v in l.tolist()]} "
              f"expert層0 q_proj grad ノルム={g.norm():.6f}")
    except RuntimeError as e:
        print(f"  suffix-dtype={sd:5s}: ★ {type(e).__name__}: {str(e)[:90]}")

try:
    C.F.flow_loss(pol, batch, noise, tm, mask_pad=True).mean().backward()
    print("  joint 経路: 通った")
except RuntimeError as e:
    print(f"  joint 経路: ★ {type(e).__name__}: {str(e)[:90]}")

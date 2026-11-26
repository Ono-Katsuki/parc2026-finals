#!/usr/bin/env python3
"""CPU・実機比率の極小モデルで joint と cached(k) を並べて測る。warmup 1 + 本測 3 回の中央値。"""
import os
import statistics
import time

os.environ.setdefault("FREEZE_PALI", "1")
os.environ.setdefault("PALI_DEPTH", "2")
os.environ.setdefault("PALI_MLP", "16384")
os.environ.setdefault("EXP_DEPTH", "2")
os.environ.setdefault("EXP_W", "1024")
os.environ.setdefault("EXP_MLP", "4096")
os.environ.setdefault("CHUNK", "50")
os.environ.setdefault("TOKLEN", "200")
os.environ.setdefault("IMRES", "224")

import torch
import check_pi05_fast_equiv as C

B = 2
pol = C.build()
batch, imgs, img_masks, noise, tm = C.make_inputs(pol, B)
pol._preprocess_images = lambda _b: (imgs, img_masks)
m = pol.model
cs, mad = pol.config.chunk_size, pol.config.max_action_dim
print(f"params {sum(p.numel() for p in m.parameters())/1e6:.0f}M / "
      f"pali depth={os.environ['PALI_DEPTH']} width=2048 mlp=16384 / "
      f"expert depth={os.environ['EXP_DEPTH']} width=1024 mlp=4096 / "
      f"prefix token=2x196+200 / chunk={cs} / batch={B}")


def once_joint():
    m.zero_grad(set_to_none=True)
    C.F.flow_loss(pol, batch, noise, tm).mean().backward()


def make_cached(k):
    g = torch.Generator().manual_seed(11)
    nz = torch.randn(B * k, cs, mad, generator=g)
    tk = torch.rand(B * k, generator=g) * 0.99 + 0.001
    holder = {}

    def run():
        m.zero_grad(set_to_none=True)
        t = time.time()
        pkv, ppad = C.F.prefix_prefill(pol, batch, "fp32")
        holder["pre"] = time.time() - t
        t = time.time()
        C.F.flow_loss_cached(pol, batch, nz, tk, k=k, suffix_dtype="fp32",
                             pkv=pkv, prefix_pad=ppad).mean().backward()
        holder["exp"] = time.time() - t
    return run, holder


def timeit(fn, n=3):
    fn()                                  # warmup
    return statistics.median([(lambda t=time.time(): (fn(), time.time() - t)[1])() for _ in range(n)])


tj = timeit(once_joint)
print(f"\njoint            : {tj*1000:7.1f} ms/step  flow {B} 本 → {B/tj:6.2f} 本/秒")
for k in (1, 2, 4, 8, 16):
    run, h = make_cached(k)
    t = timeit(run)
    print(f"cached k={k:<2}       : {t*1000:7.1f} ms/step  flow {B*k:2d} 本 → {B*k/t:6.2f} 本/秒 "
          f"(prefix {h['pre']*1000:6.1f} / expert {h['exp']*1000:6.1f} ms) "
          f"joint比 {(B*k/t)/(B/tj):4.2f}x")

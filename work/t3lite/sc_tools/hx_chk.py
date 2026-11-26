#!/usr/bin/env python3
"""hx_lib.py の検算: 組み直した入力での頭の指の出力と記録の g の差を、回ごとに。 usage: hx_chk.py <版> <組_k>"""
import sys, numpy as np, torch
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
H, mu, sd, hd = L.head(); ver, sk = sys.argv[1], sys.argv[2]
for j, E in L.eps(ver, sk):
    B = L.build(ver, sk, j, E, hd)
    if B is None: print(f"  {j['task'][:40]:40s} ep{j['ep']} 組み直せない(回す型か探針なし)"); continue
    X, g, ZL = B; idx = np.where((np.abs(g) < 1) & np.array([bool(d["held"]) for d in E]))[0]
    if len(idx) < 5: print(f"  {j['task'][:40]:40s} ep{j['ep']} 持っている step が少ない"); continue
    b, l = L.fit_bow(H, mu, sd, X, g, idx); X[:, 35:37] = b
    with torch.no_grad(): y = H((torch.as_tensor(X) - mu) / sd)[:, 6].numpy()
    m = np.abs(g) < 1; er = np.abs(y[m] - g[m]); eh = np.abs(y[idx] - g[idx])
    print(f"  {j['task'][:40]:40s} ep{j['ep']} {len(E):3d} step ZL {ZL * 100:.1f} bow {b[0]:+.2f} {b[1]:+.2f} | 差 全体 中央 {np.median(er):.3f} 最大 {er.max():.2f} | 持っている間 中央 {np.median(eh):.3f} 90% {np.quantile(eh, .9):.3f} 最大 {eh.max():.2f}")

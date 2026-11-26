#!/usr/bin/env python3
"""★ 11/21 付け直しで指の向きが変わったコマを本ごとに見る(測定専用)。usage: flip_dump.py <付け直しの束> <元の束> [本数]
   出力: 本ごとに、指の向きが変わったコマの数・向き(閉→開 / 開→閉)・最初のコマの位置(全体の何 %)・そのコマでの置き場との水平距離と高さの差(x[11:14])・元の本で開く指令が最初に出るコマとの差"""
import sys
from pathlib import Path
import numpy as np
new, old = Path(sys.argv[1]), Path(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
c2o = o2c = nf = 0; rows = []; lead = []
for p in sorted(new.glob("*.npz")):
    if p.is_symlink(): continue
    z0 = np.load(old / p.name); z1 = np.load(p); y0, y1, x = z0["y"], z1["y"], z0["x"]
    f = (y0[:, 6] > 0) != (y1[:, 6] > 0)
    if not f.any(): continue
    nf += 1; t = np.flatnonzero(f); a = int(((y0[t, 6] > 0) & (y1[t, 6] <= 0)).sum()); b = len(t) - a; c2o += a; o2c += b
    held = np.flatnonzero(x[:, 30] > 0); t0 = t[0]
    op0 = np.flatnonzero((y0[:, 6] < 0) & (np.arange(len(y0)) > (held[0] if len(held) else 0)))
    ld = int(op0[0] - t0) if len(op0) else None; lead.append(ld if ld is not None else 999)
    rows.append((p.stem[:70], len(x), len(t), a, b, f"{100 * t0 / len(x):.0f}%", f"{np.linalg.norm(x[t0, 11:13]) * 100:.1f}cm", f"{x[t0, 13] * 100:+.1f}cm", ld, int(x[t0, 30] > 0)))
print(f"{new.name}: 指の向きが変わる本 {nf}・閉→開 {c2o} コマ・開→閉 {o2c} コマ・元の本の開く指令までのコマ数の中央値 {np.median(lead):.0f}")
for r in rows[:n]: print("  ", *r)

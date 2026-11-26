#!/usr/bin/env python3
"""★ 11/20 rt_guard.py が |z|>3 で落ちたとき、どの本・どの家族・どの次元の行き過ぎかを数える(机上。再生しない)。
   z は rt_guard と同じ(対の元の本を全部合わせた平均・標準偏差)。本ごとに |z|>3 の step の数(元・新)と |a| の最大を出し、作り手・家族でまとめる。
   usage: RT_SET=t1 rt_zscan.py <take.json> [次元(既定 3,4,5)]"""
import collections, json, os, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import rt_guard as G

T = json.load(open(sys.argv[1])); dims = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3,4,5").split(",")]
rows = []
for on, out in sorted(T.items()):
    o = G.load(G.ORIG / on); n = G.load(out)
    if o["ok"] and n["ok"]: rows.append((on, o["a"][:, :6], n["a"][:, :6]))
ao = np.concatenate([r[1] for r in rows]); mu = ao.mean(0); sd = ao.std(0) + 1e-9
print("平均 " + " ".join(f"{v:+.4f}" for v in mu) + "  標準偏差 " + " ".join(f"{v:.4f}" for v in sd) + "  3σ の線 |a-μ| > " + " ".join(f"{3 * v:.3f}" for v in sd))
fam = lambda s: re.sub(r"_(light|table|tb|bg|floor|wall|tex|cam|noise|ris|lang|obj|layout|add|view)[_0-9a-z]*$", "", re.sub(r"_[0-9a-f]{8}\.npz$", "", s.split("__", 1)[1]))[:70]
for d in dims:
    zo = [(np.abs((r[1][:, d] - mu[d]) / sd[d]) > 3).sum() for r in rows]; zn = [(np.abs((r[2][:, d] - mu[d]) / sd[d]) > 3).sum() for r in rows]
    zo = np.array(zo); zn = np.array(zn); no = sum(len(r[1]) for r in rows); nn = sum(len(r[2]) for r in rows)
    print(f"== 次元 {d}: |z|>3 の step 元 {zo.sum()}/{no}({100 * zo.sum() / no:.2f}%)→ 新 {zn.sum()}/{nn}({100 * zn.sum() / nn:.2f}%)・行き過ぎのある本 元 {int((zo > 0).sum())} → 新 {int((zn > 0).sum())}・新で増えた本 {int((zn > zo).sum())}・減った本 {int((zn < zo).sum())}")
    lim = 1.5 * 100 * zo.sum() / no + 0.2; print(f"   線 {lim:.2f}% = 新の step {nn} のうち {int(lim / 100 * nn)} step まで(超過 {int(zn.sum() - lim / 100 * nn)} step)")
    by = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); 
    for (on, a, b), x, y in zip(rows, zo, zn):
        for key in ("作り手 " + on.split("__")[0], "家族 " + fam(on)):
            v = by[key]; v[0] += 1; v[1] += x; v[2] += y; v[3] += len(a); v[4] += len(b)
    for k, v in sorted(by.items(), key=lambda kv: -(kv[1][2] - kv[1][1]))[:14]:
        print(f"   {k[:84]:84s} 本 {v[0]:4d}  元 {v[1]:5d}({100 * v[1] / v[3]:.2f}%)→ 新 {v[2]:5d}({100 * v[2] / v[4]:.2f}%)")
    mo = np.array([np.abs(r[1][:, d]).max() for r in rows]); mn = np.array([np.abs(r[2][:, d]).max() for r in rows])
    print(f"   本ごとの |a| の最大: 元 中央 {np.median(mo):.3f}・95% {np.percentile(mo, 95):.3f}・最大 {mo.max():.3f}  → 新 中央 {np.median(mn):.3f}・95% {np.percentile(mn, 95):.3f}・最大 {mn.max():.3f}・新の最大 > 元の最大 の本 {int((mn > mo + 1e-9).sum())}/{len(rows)}")

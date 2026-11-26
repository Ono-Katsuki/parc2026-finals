#!/usr/bin/env python3
"""軌跡(行動列)から、指の指令の区切り(閉じ始め・開き始め)を回ごとに取り、2 つの版を同じ回で並べる。 usage: grip_tab.py <組(off951 など)> <版A> <版B> [-v]"""
import json, sys, glob, numpy as np
V = "-v" in sys.argv; A = [a for a in sys.argv[1:] if a != "-v"]; st = A[0]; D = "work/t3lite/fxh/"
def load(nm):
    R = {}
    for f in sorted(glob.glob(f"{D}rq_{nm}_{st}_[0-9].json")):
        for r in json.load(open(f)): R[(r["task"], r["ep"])] = r
    T = {}
    for k, r in R.items():
        f = glob.glob(f"{D}rq_{nm}_{st}_tj/{k[0][:120]}_ep{k[1]}.npz")
        if not f: continue
        g = np.load(f[0], allow_pickle=True)["traj"][:, 20]; seg = [(0, g[0])]
        for t in range(1, len(g)):
            if g[t] != g[t - 1]: seg.append((t, g[t]))
        T[k] = (r, seg, len(g))
    return T
X, Y = load(A[1]), load(A[2]); rows = []
for k in sorted(X):
    if k not in Y: continue
    (ra, sa, na), (rb, sb, nb) = X[k], Y[k]
    ca = [t for t, g in sa if g > 0]; cb = [t for t, g in sb if g > 0]; oa = [t for t, g in sa[1:] if g < 0]; ob = [t for t, g in sb[1:] if g < 0]
    oka, okb = ra["done"] and not ra["collided"], rb["done"] and not rb["collided"]
    rows.append((k, oka, okb, ra, rb, ca, cb, oa, ob))
    if V or (ra["done"] and rb["done"]) and abs(ra["steps"] - rb["steps"]) >= 12 or oka != okb:
        m = lambda r, ok: ("ok " if ok else ("衝d" if r["done"] else "-- ")) + f"{r['steps']:3d}"
        print(f"{k[0][:44]:44s} ep{k[1]:2d} | {m(ra, oka)} 閉 {ca[:5]} 開 {oa[:5]} | {m(rb, okb)} 閉 {cb[:5]} 開 {ob[:5]}")
both = [r for r in rows if r[3]["done"] and r[4]["done"]]
print(f"{st} {A[1]} vs {A[2]}: 同じ回 {len(rows)}・両方 done {len(both)}")
if both:
    f = lambda i: np.array([r[i][0] if r[i] else np.nan for r in both]); c1a, c1b = f(5), f(6); o1a = np.array([r[7][-1] if r[7] else np.nan for r in both]); o1b = np.array([r[8][-1] if r[8] else np.nan for r in both])
    sa = np.array([r[3]["steps"] for r in both]); sb = np.array([r[4]["steps"] for r in both]); na = np.array([len(r[5]) for r in both]); nb = np.array([len(r[6]) for r in both])
    print(f"  最初の閉じ 中央 {np.nanmedian(c1a):.0f} → {np.nanmedian(c1b):.0f}(差の中央 {np.nanmedian(c1b - c1a):+.0f})・最後の開き {np.nanmedian(o1a):.0f} → {np.nanmedian(o1b):.0f}(差 {np.nanmedian(o1b - o1a):+.0f})・step {np.median(sa):.0f} → {np.median(sb):.0f}(差の中央 {np.median(sb - sa):+.0f})・閉じの回数の平均 {na.mean():.2f} → {nb.mean():.2f}・閉じ 2 回以上 {int((na > 1).sum())} → {int((nb > 1).sum())}")
    print(f"  最後の開きから done まで 中央 {np.nanmedian(sa - o1a):.0f} → {np.nanmedian(sb - o1b):.0f}")

"""★ 11/21 「置く所の上で、下向きの指令が小さいまま(−0.1〜0)這うように下がる」区間を、成功・失敗の全部の本で数える。
   条件: 指は閉じる指令・水平の指令 |x|,|y| < 0.05・z の指令が −0.12〜−0.005 が 12 step 以上続く。
   usage: creep_scan.py <tj dir> [<tj dir> ...]"""
import numpy as np, json, glob, sys, collections
tot = collections.Counter(); rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, a = T[:, :3], T[:, 14:21]; ok = bool(m["done"] and not m["collided"]); kind = "成功" if ok else ("衝突" if m["done"] else "時間切れ")
        c = (a[:, 6] > 0) & (np.abs(a[:, 0]) < 0.05) & (np.abs(a[:, 1]) < 0.05) & (a[:, 2] > -0.12) & (a[:, 2] < -0.005)
        best = (0, 0); i = 0
        while i < len(c):
            if c[i]:
                k = i
                while k < len(c) and c[k]: k += 1
                if k - i > best[1]: best = (i, k - i)
                i = k
            else: i += 1
        tot[kind] += 1
        if best[1] >= 12:
            tot[kind + "・這う"] += 1; rows.append((best[1], kind, d.split("/")[-1][5:-3], m["task"][:52], m["ep"], m["steps"], best[0], round(float(p[best[0], 2] - p[min(best[0] + best[1], len(p) - 1), 2]) * 100, 1)))
print(dict(tot))
for r in sorted(rows, reverse=True): print(f"  {r[0]:4d} step  {r[1]:5s} {r[2]:5s} {r[3]:52s} ep{r[4]} 全 {r[5]:3d}・開始 {r[6]:3d}・その間に下がった {r[7]} cm")

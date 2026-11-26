#!/usr/bin/env python3
"""本(課題名の一部)の全部の本数を、閉じ始めの手の向き st[4] の符号で 2 群に分けて成功を数える。usage: bookyaw2.py <課題名の一部> <名_条件> ..."""
import json, sys, os
key = sys.argv[1]; rows = []
for n in sys.argv[2:]:
    for k in (0, 1):
        f = f"/root/sim/out/{n}_{k}"
        if not (os.path.exists(f + ".json") and os.path.exists(f + ".xlog")): continue
        R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        eps, cur = [], None
        for l in open(f + ".xlog"):
            d = json.loads(l)
            if "reset" in d: cur = []; eps.append(cur)
            elif "x" in d and cur is not None: cur.append(d)
        eps = [e for e in eps if e]
        if len(eps) != len(R): print("★ 数が合わない", n, k, len(R), len(eps)); continue
        for r, e in zip(R, eps):
            if key not in r["task"]: continue
            c = next((x for x in e if x["g"] > 0), e[-1])
            rows.append((n, r["task"][2:15], r["ep"], int(bool(r["done"]) and not r["collided"]), r["steps"], c["t"], c["x"][3], c["x"][4], c["x"][10], r.get("obj_lift_max", -1)))
for r in rows: print("%-11s %s ep%d 成功 %d step %3d 閉じ t%3d 向き %+.2f %+.2f 高さの差 %+.3f 持上 %.3f" % r)
for nm, sel in (("st[4] < -0.8", lambda v: v < -0.8), ("-0.8〜+0.8", lambda v: -0.8 <= v <= 0.8), ("st[4] > +0.8", lambda v: v > 0.8)):
    g = [r for r in rows if sel(r[7])]; print(nm, "本数", len(g), "成功", sum(r[3] for r in g))

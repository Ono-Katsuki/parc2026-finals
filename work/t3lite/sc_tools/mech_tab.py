#!/usr/bin/env python3
"""機構(課題名の頭 A/C/D/E)ごとの done・成功・step。 usage: mech_tab.py <版> <組_k…> [-t = 課題ごと]"""
import json, sys, os, collections, numpy as np
D = "work/t3lite/fxh/"; nm = sys.argv[1]; T = collections.defaultdict(lambda: [0, 0, 0, []]); K = collections.defaultdict(lambda: [0, 0, 0, []]); V = "-t" in sys.argv
for s in [a for a in sys.argv[2:] if a != "-t"]:
    f = f"{D}rq_{nm}_{s}.json"
    if not os.path.exists(f): print("無い", f); continue
    for r in json.load(open(f)):
        m = r["task"][:2] if r["task"][1] == "_" else "配布"; ok = r["done"] and not r["collided"]
        for d, k in ((T, (s.split("_")[0], m)), (K, (s.split("_")[0], r["task"]))):
            d[k][0] += 1; d[k][1] += r["done"]; d[k][2] += ok
            if ok: d[k][3].append(r["steps"])
for (s, m), v in sorted(T.items()): print(f"{nm} {s:7s} {m:4s}: {v[0]:3d} 本 done {v[1]:3d} 成功 {v[2]:3d}({100 * v[2] / v[0]:3.0f}%) 成功の step 中央 {np.median(v[3]) if v[3] else float('nan'):.0f}")
if V:
    for (s, t), v in sorted(K.items()): print(f"  {s:7s} {v[2]}/{v[0]} done {v[1]} {t[:110]}")

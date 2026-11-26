#!/usr/bin/env python3
"""配布 4 課題(off951)の 1 回ごとの結果を版ごとに並べる。usage: off_tab.py <組> <名…>"""
import json, sys, os
D = "work/t3lite/fxh/"; S = sys.argv[1]
def ld(nm, s):
    for p in (f"{D}rq_{nm}_{s}.json", f"{D}{nm}_{s}.json"):
        if os.path.exists(p):
            j = json.load(open(p)); return j if isinstance(j, list) else j.get("episodes") or j.get("results")
f = lambda e: ("ok" if e["done"] and not e["collided"] else "衝d" if e["done"] else "衝" if e["collided"] else "--") + str(e["steps"])
for s in (S + "_0", S + "_1"):
    R = {n: ld(n, s) for n in sys.argv[2:]}; R = {n: v for n, v in R.items() if v}
    if not R: continue
    n0 = next(iter(R)); print(s, "版:", " | ".join(R))
    for i, e in enumerate(R[n0]):
        print(f"  ep{i:2d} {e['task'][:38]:38s} " + " | ".join(f"{f(v[i]):6s}" if i < len(v) else "  -   " for v in R.values()))

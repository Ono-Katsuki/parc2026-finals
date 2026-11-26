#!/usr/bin/env python3
"""版どうしで、同じ回の成否が違う・成功どうしで step が N 以上違う回だけを並べる。 usage: ver_diff.py <N> <組_k,…> <版…>"""
import json, sys, os
N = int(sys.argv[1]); SS = sys.argv[2].split(","); VS0 = sys.argv[3:]; D = "work/t3lite/fxh/"
f = lambda r: "   ?   " if r is None else (("ok " if r["done"] and not r["collided"] else ("衝d" if r["done"] else ("衝 " if r["collided"] else "-- "))) + f"{r['steps']:3d} ")
for s in SS:
    J = {v: {(r["task"], r["ep"]): r for r in json.load(open(f"{D}rq_{v}_{s}.json"))} for v in VS0 if os.path.exists(f"{D}rq_{v}_{s}.json")}; VS = list(J)
    if not VS: continue
    print(s, " | ".join(v[-8:] for v in VS), "  ", " ".join(f"{v[-8:]} {sum(r['done'] and not r['collided'] for r in J[v].values())}/{len(J[v])}" for v in VS))
    for k in J[VS[0]]:
        rs = [J[v].get(k) for v in VS]; ok = [r is not None and r["done"] and not r["collided"] for r in rs]; st = [r["steps"] for r, o in zip(rs, ok) if o]; dn = [r is not None and r["done"] for r in rs]
        if len(set(ok)) > 1 or len(set(dn)) > 1 or (st and max(st) - min(st) >= N): print(f"  {k[0][:44]:44s} ep{k[1]} " + " | ".join(f(r) for r in rs))

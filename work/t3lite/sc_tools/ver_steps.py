#!/usr/bin/env python3
"""同じ回(課題・ep)を版どうしで並べる: 成功/衝突と step。 usage: ver_steps.py <組_k> <版…>"""
import json, sys, os
s = sys.argv[1]; VS = sys.argv[2:]; D = "work/t3lite/fxh/"; J = {}
for v in VS:
    p = f"{D}rq_{v}_{s}.json"
    if os.path.exists(p): J[v] = {(r["task"], r["ep"]): r for r in json.load(open(p))}
VS = [v for v in VS if v in J]; keys = list(J[VS[0]].keys()); print(s, " | ".join(v[-12:] for v in VS))
f = lambda r: "   ?   " if r is None else (("ok " if r["done"] and not r["collided"] else ("衝d" if r["done"] else ("衝 " if r["collided"] else "-- "))) + f"{r['steps']:3d} ")
for k in keys: print(f"  {k[0][:38]:38s} ep{k[1]} " + " | ".join(f(J[v].get(k)) for v in VS))
for v in VS:
    ok = [r for r in J[v].values() if r["done"] and not r["collided"]]; print(f"  {v}: 成功 {len(ok)}/{len(J[v])}・done {sum(r['done'] for r in J[v].values())}・成功の step 平均 {sum(r['steps'] for r in ok) / max(len(ok), 1):.1f}")

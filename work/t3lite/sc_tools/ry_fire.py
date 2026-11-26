#!/usr/bin/env python3
"""ry(回してつまむ)が立った回を、ry なしの版(kzs15fdcgdbg)・kzp の同じ回と並べる。 usage: ry_fire.py <組_k…>"""
import json, sys, os
D = "work/t3lite/fxh/"; nm = "kzs15fdcgy4dbg"; T = {}
f = lambda r: "  ?   " if r is None else (("ok " if r["done"] and not r["collided"] else ("衝d" if r["done"] else ("衝 " if r["collided"] else "-- "))) + f"{r['steps']:3d}")
ld = lambda v, s: ({(r["task"], r["ep"]): r for r in json.load(open(f"{D}rq_{v}_{s}.json"))} if os.path.exists(f"{D}rq_{v}_{s}.json") else {})
for s in sys.argv[1:]:
    R = json.load(open(f"{D}rq_{nm}_{s}.json")); B = ld("kzs15fdcgdbg", s); K = ld("kzp", s); E = []; cur = None
    for l in open(f"{D}rq_{nm}_{s}.dbg.jsonl"):
        d = json.loads(l)
        if cur is None or d["t"] <= cur[-1]["t"]: cur = []; E.append(cur)
        cur.append(d)
    assert len(E) == len(R), (s, len(E), len(R))
    for r, e in zip(R, E):
        ry = e[0]["ry"]; on = bool(ry[0]); k = (r["task"], r["ep"]); c = T.setdefault((s.split("_")[0], on), [0, 0, 0, 0, 0, 0]); ok = lambda x: bool(x and x["done"] and not x["collided"]); cd = lambda x: bool(x and x["done"] and x["collided"])
        c[0] += 1; c[1] += ok(r); c[2] += ok(B.get(k)); c[3] += ok(K.get(k)); c[4] += cd(r); c[5] += cd(B.get(k))
        if on: print(f"  {s:9s} {r['task'][:52]:52s} ep{r['ep']} ry {[round(v, 2) for v in ry[1:]]} 今 {f(r)} | ry なし {f(B.get(k))} | kzp {f(K.get(k))}")
print("組・ry: 本数 / 今 / ry なし / kzp の成功 | done で衝突 今 / ry なし")
for k, v in sorted(T.items()): print(f"  {k[0]:7s} ry {'立つ' if k[1] else 'なし'}: {v[0]:3d} 本 今 {v[1]:3d} ry なし {v[2]:3d} kzp {v[3]:3d} | 衝d {v[4]} / {v[5]}")

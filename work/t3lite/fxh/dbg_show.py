#!/usr/bin/env python3
"""★ 11/22 測定専用の書き出し(dbg jsonl)を本ごとに分け、指定の本の step を間引いて並べる(見るだけ)。
   usage: dbg_show.py <dbg.jsonl> <本の番号(0 始まり)> [間引き=20]"""
import json, sys, numpy as np
D = [json.loads(l) for l in open(sys.argv[1])]; E = []
for d in D:
    if not E or d["t"] < E[-1][-1]["t"]: E.append([])
    E[-1].append(d)
k = int(sys.argv[2]); st = int(sys.argv[3]) if len(sys.argv) > 3 else 20; e = E[k]; print("本", len(E), "この本の step", len(e), "キー", sorted(e[0].keys()))
f = lambda v: np.round(np.asarray(v, float), 3).tolist() if isinstance(v, (list, tuple)) else v
for d in e[::st] + [e[-1]]:
    print({a: f(d[a]) for a in ("t", "nrq", "held", "lf", "hf", "w", "g", "dl", "dfire", "ncl") if a in d}, "e", f(d["e"][:3]), "r0", f(d["r0"][:3]), "r1", f(d["r1"][:3]) if d.get("r1") is not None else None, "prior", f(d.get("prior")))

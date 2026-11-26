#!/usr/bin/env python3
"""★ 11/22 2 マグ(配布・off951): 聞き直しの見当と、公式 init の 2 つ目のマグの本当の位置($SC/mug2.py の json)のずれを本ごとに。途中のファイルでも読める(最後の本は途中)。
   usage: dbg_mug2.py <mug2.json> <dbg.jsonl> [<dbg.jsonl> ...]"""
import json, sys, numpy as np
T = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    E = []
    for l in open(f):
        r = json.loads(l)
        if "white mug" not in r["ins"]: continue
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    print(f.split("/")[-1])
    for k, e in enumerate(E[:10]):
        tr = np.array(T[str(k)]["white_yellow_mug_1_main"]); p = [r["prior"] for r in e if r["nrq"] == 1][:1]
        if not p: print(f"  init {k} step {e[-1]['t']} 聞き直しなし"); continue
        d = np.array(p[0][:3]) - tr; print(f"  init {k} step {e[-1]['t']:3d} 見当のずれ x {d[0]*100:+5.1f} y {d[1]*100:+5.1f} cm(距離 {np.linalg.norm(d[:2])*100:4.1f})")

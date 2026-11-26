#!/usr/bin/env python3
"""指が開いたまま(w ≥ 3cm)「指で持てた」(hf)が立った瞬間を数える(11/24・sim は回さない)。
   立つ直前に閉じの指令(g > 0)が何 step 続いていたか(run)と、そのあと 15 step のうちに指が空で閉じ切ったか(w < 4mm = 空振り)を並べる。
   usage: hf_edge.py <版> <組_k …> [-v]"""
import sys, numpy as np
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; T = {}
for sk in a[1:]:
    for j, E in L.eps(ver, sk):
        s = bool(j["done"] and not j["collided"]); ph = False; run = 0; seen = False
        for i, d in enumerate(E):
            edge = d["hf"] and not ph and d["w"] >= .03; ph = bool(d["hf"])
            if edge:
                fut = [x["w"] for x in E[i + 1:i + 16]]; emp = bool(fut) and min(fut) < .004; k = (min(run, 4), emp); T.setdefault(k, [0, 0]); T[k][0] += 1; T[k][1] += s
                if V and (run <= 2 or emp) : print(f"  {sk} {j['task'][:44]:44s} ep{j['ep']} {'done' if s else '----'} {j['steps']:3d} t={d['t']:3d} run {run} w {d['w'] * 1000:.1f}mm → 15 step 先までの最小 {min(fut) * 1000 if fut else -1:.1f}mm")
            run = run + 1 if d["g"] > 0 else 0
print("run(立つ直前まで閉じの指令が続いた step・4 は 4 以上) × 空振り → 回数(うちその回が厳しい成功)")
for k in sorted(T): print(f"  run {k[0]} {'空振り' if k[1] else '持てた  '} {T[k][0]:4d}({T[k][1]})")

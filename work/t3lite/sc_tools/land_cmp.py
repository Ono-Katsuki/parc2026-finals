#!/usr/bin/env python3
"""着地を引き伸ばした再生(land_stretch.py)と元の再生を回ごとに並べる: done・step・動かした物以外の最大の動き[mm]。
   usage: land_cmp.py <元の版> <組_k> <比べる版…>"""
import json, sys
D = "work/t3lite/fxh/"; V0, s = sys.argv[1], sys.argv[2]
def load(v):
    out = {}
    for r in (json.loads(l) for l in open(f"{D}rp_{v}_{s}.jsonl")):
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); m = max([max(x) for k, x in ser.items() if k != r["obj"] and x] or [0.0]); out[(r["task"], r["ep"])] = (r["done"], r["steps"], 1000 * m)
    return out
A = load(V0); B = [load(v) for v in sys.argv[3:]]; tot = [[0, 0] for _ in range(len(B) + 1)]
import numpy as np
for key, (d, st, m) in A.items():
    T = np.load(f"{D}rq_{V0}_{s.rsplit('_', 1)[0]}_tj/{key[0][:120]}_ep{key[1]}.npz", allow_pickle=True)["traj"]
    if not (d and len(T) < 300 and T[-1, 16] < -.9 and T[-1, 20] > 0): continue
    row = f"{key[0][:52]:52s} ep{key[1]} 元 step {st:3d} 支え {m:5.1f}"; tot[0][0] += 1; tot[0][1] += m < 1
    for i, b in enumerate(B):
        d2, st2, m2 = b.get(key, (None, 0, 0)); row += f" | {'done' if d2 else '----'} {st2:3d} 支え {m2:5.1f}"; tot[i + 1][0] += bool(d2); tot[i + 1][1] += bool(d2) and m2 < 1
    print(row)
print("全速で着地した done の回:", tot[0][0], "| 支えが 1mm 以内: 元", tot[0][1], *[f"/ {v} done {t[0]} 1mm 以内 {t[1]}" for v, t in zip(sys.argv[3:], tot[1:])])

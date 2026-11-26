#!/usr/bin/env python3
"""流し直しの 1 本について、最初の閉じの前後の「支え(皿など)の動き・物の動き・指幅・接触の始まり」を並べる。 usage: rp_grasp.py <jsonl> <ep,ep,…> <支えの名前の一部>"""
import json, sys, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; key = sys.argv[3]
for i in [int(v) for v in sys.argv[2].split(",")]:
    r = R[i]; ser = dict(r.get("oser", {})); ser.update(r["ser"]); gw = np.asarray(r["gw"]); op = np.asarray(r["op"])
    c0 = next((t for t in range(1, len(gw)) if gw[t] < gw[t - 1] - 5e-4), None)
    print(f"ep{i} {r['task'][:60]} done {r['done']} 衝突 {r['collided']} {r['steps']} step | 閉じ始め t{c0} | 接触の始まり:", {k: v for k, v in r["con"].items() if key in k or "robot" in k or "finger" in k or "gripper" in k})
    for n, v in ser.items():
        if key not in n: continue
        v = np.asarray(v) * 1000
        for t in range(max(0, c0 - 3), min(len(v), c0 + 14)):
            print(f"   t{t:3d} 指 {gw[t]:.4f} {n[:14]} {v[t]:5.2f}mm 物 xy {np.round((op[t, :2] - op[max(0, c0 - 3), :2]) * 1000, 1)}mm z {1000 * (op[t, 2] - op[0, 2]):+.1f}mm")

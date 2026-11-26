#!/usr/bin/env python3
"""閉じ始めの「手 − 物」(mm)と、閉じる間に物が押された量・支えの動き。 usage: rp_pinch.py <版> <組_k> [課題名の一部]"""
import json, sys, glob, numpy as np
nm, s = sys.argv[1], sys.argv[2]; pat = sys.argv[3] if len(sys.argv) > 3 else ""; D = "work/t3lite/fxh/"
R = [json.loads(l) for l in open(f"{D}rp_{nm}_{s}.jsonl")]; st = s.rsplit("_", 1)[0]
for i, r in enumerate(R):
    if pat not in r["task"]: continue
    f = glob.glob(f"{D}rq_{nm}_{st}_tj/{r['task'][:120]}_ep{r['ep']}.npz")
    if not f: continue
    T = np.load(f[0], allow_pickle=True)["traj"]; gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = min(len(T), len(gw))
    C = [t for t in range(1, n) if gw[t] < gw[t - 1] - 5e-4 and not (t > 1 and gw[t - 1] < gw[t - 2] - 5e-4)]
    ser = dict(r.get("oser", {})); ser.update(r["ser"]); out = []
    for c0 in C[:3]:
        c1 = next((t for t in range(c0, n - 1) if abs(gw[t + 1] - gw[t]) < 1e-4), min(c0 + 8, n - 1)); d = (T[c0, :3] - op[c0]) * 1000; push = (op[c1, :2] - op[c0, :2]) * 1000
        sup = max([1000 * max(v[c0:c1 + 8] or [0]) - 1000 * v[max(c0 - 1, 0)] for k, v in ser.items() if len(v) > c0] or [0])
        out.append(f"t{c0} 手−物 x {d[0]:+5.1f} y {d[1]:+5.1f} z {d[2]:+5.1f} 幅 {gw[c1]:.4f} 押し x {push[0]:+4.1f} y {push[1]:+4.1f} 支え +{sup:.1f}")
    print(f"ep{i:2d} {r['task'][:40]:40s} {'ok ' if r['done'] and not r['collided'] else ('衝d' if r['done'] else '-- ')}{r['steps']:3d} | " + " | ".join(out))

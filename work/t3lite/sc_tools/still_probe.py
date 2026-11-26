#!/usr/bin/env python3
"""何もしない(ゼロの行動)で 300 step 進めたとき、どの物が 1mm(L1)超動くかを見る(測定専用・物差しの init を読むだけ)。
   usage: still_probe.py <bddl> <pruned_init> [回数=2]"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
env = TX.make_env(Path(_av[1])); S = torch.load(_av[2], weights_only=False); N = int(_av[3]) if len(_av) > 3 else 2
dim = env.robots[0].action_dim
for k in range(N):
    env.reset(); env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward()
    for _ in range(10): o = env.step(np.zeros(dim))[0]
    P0 = {kk[:-4]: np.asarray(v).copy() for kk, v in o.items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk}; mx = {}; at = {}
    for t in range(300):
        o = env.step(np.zeros(dim))[0]
        for n, p in P0.items():
            dd = float(np.sum(np.abs(np.asarray(o[n + "_pos"]) - p)))
            if dd > mx.get(n, 0): mx[n] = dd
            if dd > 0.001 and n not in at: at[n] = t
    print(f"#{k}", {n: (round(1000 * v, 2), at.get(n)) for n, v in sorted(mx.items(), key=lambda kv: -kv[1])[:5]}, flush=True)
print("STILL_PROBE_DONE")

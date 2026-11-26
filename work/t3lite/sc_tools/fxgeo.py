import os, sys, re, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
B = json.load(open("work/t3lite/fx_bddl/BENCH.json"))
def verts(sim, g):
    m = sim.model; i = m.geom_dataid[g]
    if i < 0: return np.asarray(sim.data.geom_xpos[g])[None]
    v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]; return v @ np.asarray(sim.data.geom_xmat[g]).reshape(3, 3).T + np.asarray(sim.data.geom_xpos[g])
stem = _av[1]; jn = _av[2]
sc = M.Scene(Path(f"work/t3lite/fx_bddl/{stem}.bddl")); sc.ends = M.TX().end_states(B[stem]["source"]); sc.reset(0); sim = sc.env.sim; m = sim.model
j = m.joint_name2id(jn); root = m.jnt_bodyid[j]; c = np.asarray(sim.data.body_xpos[root]); print("q", round(float(sim.data.qpos[m.jnt_qposadr[j]]), 3), "軸の位置", np.round(c, 3), "手先", np.round(sc.eef(), 3))
V = np.concatenate([verts(sim, g) for g in range(m.ngeom) if m.geom_bodyid[g] == root and m.geom_contype[g] + m.geom_conaffinity[g] > 0]); print("頂点", len(V), "z", np.round([V[:, 2].min(), V[:, 2].max()], 3), "x", np.round([V[:, 0].min(), V[:, 0].max()], 3), "y", np.round([V[:, 1].min(), V[:, 1].max()], 3))
for z0 in np.arange(V[:, 2].min(), V[:, 2].max(), .01):
    S = V[(V[:, 2] >= z0) & (V[:, 2] < z0 + .01)]
    if len(S) < 3: continue
    d = S[:, :2] - c[:2]; r = np.linalg.norm(d, axis=1); far = d[np.argmax(r)]; cov = np.cov(d.T); w, U = np.linalg.eigh(cov); u = U[:, 1]
    print(f"  z {z0:.3f}〜 n {len(S):4d} 半径 max {r.max():.3f} 最遠点の角 {np.degrees(np.arctan2(far[1], far[0])):+6.1f}° 主軸 {np.degrees(np.arctan2(u[1], u[0])):+6.1f}° 長さ±{np.abs(d @ u).max():.3f} 幅±{np.abs(d @ U[:, 0]).max():.3f}")
tb = [n for n in sc.o if n.endswith("_pos")][:0]

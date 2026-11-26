import os, sys, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
B = json.load(open("work/t3lite/fx_bddl/BENCH.json")); stem = _av[1]
sc = M.Scene(Path(f"work/t3lite/fx_bddl/{stem}.bddl")); sc.ends = M.TX().end_states(B[stem]["source"]); sc.reset(0)
sim = sc.env.sim; m = sim.model; j = m.joint_name2id(_av[2]); b = m.jnt_bodyid[j]; hg = np.asarray(sim.data.body_xpos[b])
kids = [i for i in range(m.nbody) if i == b or m.body_parentid[i] == b or m.body_parentid[m.body_parentid[i]] == b]
gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in kids and m.geom_type[g] == 6 and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
pan = max(gs, key=lambda g: m.geom_size[g].max()); R = np.asarray(sim.data.geom_xmat[pan]).reshape(3, 3); d = R[:2, int(np.argmax(m.geom_size[pan][:2]))].copy()
if (np.asarray(sim.data.geom_xpos[pan])[:2] - hg[:2]) @ d < 0: d = -d
d /= np.linalg.norm(d); n = np.array([-d[1], d[0]]); print("蝶番", np.round(hg, 3), "向き", np.round(d, 3), "q", round(float(sim.data.qpos[m.jnt_qposadr[j]]), 3), "robot base", np.round(sim.data.body_xpos[m.body_name2id("robot0_base")], 3))
for g in gs:
    c = np.asarray(sim.data.geom_xpos[g]); Rg = np.asarray(sim.data.geom_xmat[g]).reshape(3, 3); s = m.geom_size[g]
    V = np.array([c + Rg @ (np.array([a, bb, cc]) * s) for a in (-1, 1) for bb in (-1, 1) for cc in (-1, 1)])
    rr = (V[:, :2] - hg[:2]) @ d; nn = (V[:, :2] - hg[:2]) @ n
    print(f"g{g} {m.body_id2name(m.geom_bodyid[g])[-14:]:14s} r {rr.min():+.3f}..{rr.max():+.3f} 閉じる側 {nn.min():+.3f}..{nn.max():+.3f} z {V[:, 2].min():.3f}..{V[:, 2].max():.3f}")

for g in range(m.ngeom):
    if m.geom_bodyid[g] in kids and g not in gs and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
        c = np.asarray(sim.data.geom_xpos[g]); print(f"g{g} 型 {m.geom_type[g]} {m.body_id2name(m.geom_bodyid[g])[-14:]} r {(c[:2]-hg[:2])@d:+.3f} 閉じる側 {(c[:2]-hg[:2])@n:+.3f} z {c[2]:.3f} 半径 {m.geom_rbound[g]:.3f} size {np.round(m.geom_size[g],3)}")
print("子の数", len(kids), [m.body_id2name(k)[-16:] for k in kids])

for g in range(m.ngeom):
    bn = m.body_id2name(m.geom_bodyid[g]) or ""
    if "microwave_1" in bn and m.geom_bodyid[g] not in kids and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
        c = np.asarray(sim.data.geom_xpos[g]); Rg = np.asarray(sim.data.geom_xmat[g]).reshape(3, 3); sz = m.geom_size[g]
        V = np.array([c + Rg @ (np.array([a, bb, cc]) * sz) for a in (-1, 1) for bb in (-1, 1) for cc in (-1, 1)]) if m.geom_type[g] == 6 else np.array([c - m.geom_rbound[g], c + m.geom_rbound[g]])
        print(f"B g{g} 型{m.geom_type[g]} {bn[-12:]} x {V[:,0].min():+.3f}..{V[:,0].max():+.3f} y {V[:,1].min():+.3f}..{V[:,1].max():+.3f} z {V[:,2].min():.3f}..{V[:,2].max():.3f}")
import robosuite.utils.transform_utils as T
e = np.asarray(sc.o["robot0_eef_pos"]); print("eef", np.round(e, 3))
for g in range(m.ngeom):
    bn = m.body_id2name(m.geom_bodyid[g]) or ""
    if ("gripper0" in bn or "hand" in bn) and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
        c = np.asarray(sim.data.geom_xpos[g]); print(f"H g{g} 型{m.geom_type[g]} {bn[-22:]} 手先から {np.round(c - e, 3)} 半径 {m.geom_rbound[g]:.3f} size {np.round(m.geom_size[g], 3)}")

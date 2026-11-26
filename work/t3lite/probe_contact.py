#!/usr/bin/env python3
"""★ 11/11 測定専用: 先生が降りて止まった所で、指が何に当たっているかを出す。usage: probe_contact.py 課題名の一部 ep 何step目 [OFFz]  env BDDL/INIT"""
import sys, os
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rt
BD = Path(os.environ.get("BDDL", "work/t3_u55")); ID = Path(os.environ.get("INIT", "work/t3_u55_init")); ep = int(_av[2]); T_ = int(_av[3]); oz = float(_av[4]) if len(_av) > 4 else 0.0
n = [f.stem for f in sorted(BD.glob("*.bddl")) if _av[1] in f.stem][0]; ip = ID / f"{n}.pruned_init"
sc = M.Scene(BD / f"{n}.bddl", torch.load(ip, weights_only=False) if ip.exists() else None); sc.reset(ep); T = M.Teacher(); o0 = sc.o0 + [0, 0, oz]
while sc.t < T_:
    e = sc.eef(); op = sc.op() + [0, 0, oz]; w = float(sc.o["robot0_gripper_qpos"][0]); a = T.act(e, op, sc.tgt, w, o0); a[6] = -1; sc.step(a)   # 開いたまま降りる
sim = sc.env.sim; e = sc.eef(); op = sc.op(); print(n[:70], "t", sc.t, "手先 - 物の原点 cm", np.round((e - op) * 100, 1), "指", round(float(sc.o["robot0_gripper_qpos"][0]), 4))
for i in range(sim.data.ncon):
    c = sim.data.contact[i]; g1 = sim.model.geom_id2name(c.geom1); g2 = sim.model.geom_id2name(c.geom2)
    if any(k in str(g) for g in (g1, g2) for k in ("gripper", "finger", "hand")): print("  接触", g1, "|", g2, "位置 - 物の原点 cm", np.round((c.pos - op) * 100, 1), "深さ mm", round(c.dist * 1000, 2))
for k in ("left_fingerpad", "right_fingerpad", "finger1_pad", "finger2_pad"):
    for gi in range(sim.model.ngeom):
        nm = sim.model.geom_id2name(gi)
        if nm and k in nm: print("  ", nm, "位置 - 物の原点 cm", np.round((sim.data.geom_xpos[gi] - op) * 100, 1))
sc.env.close()

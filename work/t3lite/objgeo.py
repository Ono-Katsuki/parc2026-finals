#!/usr/bin/env python3
"""★ 11/11 測定専用: 物の形(衝突 geom の頂点の広がり)を物の座標と世界の座標で出す。usage: objgeo.py 課題名の一部 [ep]"""
import sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch, mujoco
from scipy.spatial.transform import Rotation as Rt
ep = int(_av[2]) if len(_av) > 2 else 0
import os; BD = Path(os.environ.get("BDDL", "work/t3_u55")); ID = Path(os.environ.get("INIT", "work/t3_u55_init"))   # ★ 11/11 BDDL=work/t3lite/gtr_bddl で 78 課題の側
for n in ([f.stem for f in sorted(BD.glob("*.bddl")) if _av[1] in f.stem] if os.environ.get("BDDL") else [l.strip() for l in open("work/evalcfg/t3_u40.txt") if _av[1] in l]):
    ip = ID / f"{n}.pruned_init"; sc = M.Scene(BD / f"{n}.bddl", torch.load(ip, weights_only=False) if ip.exists() else None); sc.reset(ep); sim = sc.env.sim; m = sim.model._model if hasattr(sim.model, "_model") else sim.model; d = sim.data._data if hasattr(sim.data, "_data") else sim.data
    bid = sim.model.body_name2id(sc.obj + "_main"); P = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b and b != bid: b = m.body_parentid[b]
        if b != bid or m.geom_contype[g] == 0: continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else: s = m.geom_size[g]; v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
        P.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.concatenate(P); op = sc.op(); Ro = Rt.from_quat(sc.o[sc.obj + "_quat"]); L = Ro.inv().apply(P - op)
    print(n[:70], "ep", ep, sc.obj, "原点", np.round(op, 3), "yaw %+.0f" % Ro.as_euler("xyz", degrees=True)[2])
    print("  物の座標 cm: x %.1f〜%.1f y %.1f〜%.1f z %.1f〜%.1f" % tuple(np.r_[L.min(0), L.max(0)].reshape(2, 3).T.ravel() * 100))
    print("  世界 cm(原点から): x %.1f〜%.1f y %.1f〜%.1f z %.1f〜%.1f | 手先 %s" % (*(np.r_[(P - op).min(0), (P - op).max(0)].reshape(2, 3).T.ravel() * 100), np.round(sc.eef(), 3)))
    sc.env.close()

import os, sys, re, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from libero.libero.envs import OffScreenRenderEnv
for stem in _av[1:]:
    bp = Path("work/t3lite/fx_bddl") / (stem + ".bddl")
    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128); env.seed(0); o = env.reset()
    for _ in range(10): o, _, d, _ = env.step(np.zeros(7))
    sim = env.sim; m = sim.model; print("==", stem[:70])
    for j in range(m.njnt):
        n = m.joint_id2name(j)
        if m.jnt_type[j] in (2, 3) and not n.startswith(("robot", "gripper")) and abs(sim.data.qpos[m.jnt_qposadr[j]]) + (1 if "button" in n or "micro" in n else 0) > 0.01:
            root = m.jnt_bodyid[j]; kids = [b for b in range(m.nbody) if b == root or m.body_parentid[b] == root or m.body_parentid[m.body_parentid[b]] == root]
            for g in range(m.ngeom):
                if m.geom_bodyid[g] in kids and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
                    print("  ", n, "geom", g, m.geom_id2name(g), "type", m.geom_type[g], "pos", np.round(sim.data.geom_xpos[g], 3), "size", np.round(m.geom_size[g], 3), "x軸", np.round(sim.data.geom_xmat[g].reshape(3, 3)[:, 0], 2))
    env.close()

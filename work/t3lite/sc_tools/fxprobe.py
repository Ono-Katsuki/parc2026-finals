import os, sys, re, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from libero.libero.envs import OffScreenRenderEnv
for stem in _av[1:]:
    bp = Path("work/t3lite/fx_bddl") / (stem + ".bddl")
    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128); env.seed(0); o = env.reset()
    for _ in range(10): o, _, d, _ = env.step(np.zeros(7))
    sim = env.sim; m = sim.model; print("==", stem[:70], "done0", d, "success", env.env._check_success())
    print(" eef", np.round(o["robot0_eef_pos"], 3))
    for j in range(m.njnt):
        n = m.joint_id2name(j)
        if m.jnt_type[j] in (2, 3) and not n.startswith(("robot", "gripper")):
            b = m.jnt_bodyid[j]; print("  joint", n, "type", m.jnt_type[j], "q", round(float(sim.data.qpos[m.jnt_qposadr[j]]), 3), "range", np.round(m.jnt_range[j], 3), "axis(w)", np.round(sim.data.xaxis[j], 2), "body", m.body_id2name(b), np.round(sim.data.body_xpos[b], 3))
    for s in range(m.nsite):
        n = m.site_id2name(s)
        if n and re.search(r"handle|knob|button|door|top_region|bottom_region|cook", n): print("  site", n, np.round(sim.data.site_xpos[s], 3))
    for g in range(m.ngeom):
        n = m.geom_id2name(g)
        if n and re.search(r"handle|knob|button", n): print("  geom", n, np.round(sim.data.geom_xpos[g], 3), np.round(m.geom_size[g], 3))
    env.close()

# ★ 11/05 手が物の上で止まる原因: 物の真上から降ろして、止まった高さと接触している geom を出す。usage: contact_probe.py <bddl 名の一部>...
import os, sys, glob
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np, torch
from libero.libero.envs import OffScreenRenderEnv
for w in sys.argv[1:]:
    b = [f for f in sorted(glob.glob(f"work/t3_u55/*{w}*.bddl")) if os.path.exists(f"work/t3_u55_init/{os.path.basename(f)[:-5]}.pruned_init")][0]; name = os.path.basename(b)[:-5]
    env = OffScreenRenderEnv(bddl_file_name=b, camera_heights=64, camera_widths=64)
    env.reset()
    st = torch.load(f"work/t3_u55_init/{name}.pruned_init", weights_only=False)
    env.sim.set_state_from_flattened(np.asarray(st[0])); env.sim.forward()
    obs = None
    for _ in range(10): obs, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    objs = env.obj_of_interest; k = [x for x in objs if f"{x}_pos" in obs][0]
    def step(t, n, tol=.005):
        global obs
        for _ in range(n):
            d = t - obs["robot0_eef_pos"]; obs, *_ = env.step(np.r_[np.clip(d * 8, -1, 1), 0, 0, 0, -1.0])
            if np.linalg.norm(d) < tol: break
    o = obs[f"{k}_pos"].copy()
    step(o + [0, 0, .15], 60); step(o + [0, 0, -.05], 60)
    sim = env.sim; nm = lambda g: sim.model.geom_id2name(g) or f"g{g}"
    print(name[-50:], k, "物 z", round(float(o[2]), 3), "手 z", round(float(obs["robot0_eef_pos"][2]), 3), "手の傾き quat", np.round(obs["robot0_eef_quat"], 2))
    seen = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]; a, b2 = nm(c.geom1), nm(c.geom2)
        if any(s in a + b2 for s in ("robot", "gripper", "finger", "hand")): seen.add((a[:28], b2[:28]))
    print("  接触", sorted(seen)[:10])
    env.close()

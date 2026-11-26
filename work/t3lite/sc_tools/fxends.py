import os, sys, re, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from libero.libero.envs import OffScreenRenderEnv
B = json.load(open("work/t3lite/fx_bddl/BENCH.json"))
for stem, v in B.items():
    ends = M.TX().end_states(v["source"])
    if not ends: print(stem[:60], "終わりの状態なし"); continue
    env = OffScreenRenderEnv(bddl_file_name=f"work/t3lite/fx_bddl/{stem}.bddl", camera_heights=64, camera_widths=64); env.reset(); sim = env.sim; m = sim.model
    js = [j for j in range(m.njnt) if m.jnt_type[j] in (2, 3) and not m.joint_id2name(j).startswith(("robot", "gripper"))]
    Q = []
    for s in ends:
        sim.set_state_from_flattened(s); sim.forward(); Q.append([float(sim.data.qpos[m.jnt_qposadr[j]]) for j in js])
    Q = np.array(Q); print(stem[2:62], len(ends), "本"); [print("   ", m.joint_id2name(j), "min %.4f 中央 %.4f max %.4f" % (Q[:, i].min(), np.median(Q[:, i]), Q[:, i].max())) for i, j in enumerate(js) if np.abs(Q[:, i]).max() > 5e-4]
    env.close()

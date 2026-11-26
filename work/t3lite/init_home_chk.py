#!/usr/bin/env python3
"""★ 11/20 init_home.py で物が動いた状態の切り分け: ホームへ戻さずに 0 行動 15 step でも動くか(元から不安定か)・どの物か。usage: init_home_chk.py <init dir> <課題名の正規表現>"""
import sys, re, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
for ip in sorted(Path(_av[1]).glob("*.pruned_init")):
    if not re.search(_av[2], ip.stem): continue
    env = TX.make_env(Path("work/t3_train") / f"{ip.stem}.bddl"); env.reset(); dim = env.robots[0].action_dim; m = env.sim.model
    J = [(j, m.jnt_qposadr[m.joint_name2id(j)]) for j in m.joint_names if m.jnt_type[m.joint_name2id(j)] == 0]
    for i, s in enumerate(torch.load(ip, weights_only=False)):
        for home in (0, 1):
            env.reset(); env.sim.set_state_from_flattened(np.asarray(s)); env.sim.forward(); p0 = {j: env.sim.data.qpos[a:a + 3].copy() for j, a in J}; eef = env.sim.data.site_xpos[env.robots[0].eef_site_id].copy()
            if home: M.home_robot(env)
            for _ in range(15): env.step(np.zeros(dim))
            mv = {j: round(float(np.linalg.norm(env.sim.data.qpos[a:a + 3] - p0[j])) * 100, 1) for j, a in J}; mv = {j: v for j, v in mv.items() if v > 1}
            print(ip.stem[:50], i, "ホーム" if home else "そのまま", "手先", eef.round(2).tolist(), "動いた", mv, {j: p0[j].round(2).tolist() for j in mv}, flush=True)
    env.close()

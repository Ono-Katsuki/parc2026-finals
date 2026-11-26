#!/usr/bin/env python3
"""★ 11/22 引き出しの中の椀のまわりの形を読むだけ(方策なし): 作り直した init(work/t3_drw_init_h)の状態で、椀の中心と、戸棚の箱の geom(世界の軸に沿った外接の範囲)を、椀から xy 15cm 以内だけ並べる。
   usage: drw_geo.py <課題名(bddl の stem)> [状態の番号=0]"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; k = int(_av[2]) if len(_av) > 2 else 0
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); s = torch.load(f"work/t3_drw_init_h/{st}.pruned_init", weights_only=False)[k]
env.sim.set_state_from_flattened(np.asarray(s)); env.sim.forward(); m = env.sim.model; d = env.sim.data
b = d.body_xpos[m.body_name2id("akita_black_bowl_1_main")].copy(); print("椀", b, "手先", d.site_xpos[m.site_name2id("gripper0_grip_site")])
for i in range(m.ngeom):
    bn = m.body_id2name(m.geom_bodyid[i])
    if "cabinet" not in bn or m.geom_type[i] != 6 or m.geom_contype[i] == 0: continue   # 箱で、当たりのある物だけ
    R = d.geom_xmat[i].reshape(3, 3); h = np.abs(R) @ m.geom_size[i]; c = d.geom_xpos[i]
    if np.all(np.abs(c[:2] - b[:2]) - h[:2] < 0.15): print(f"  {bn[-28:]:28s} {m.geom_id2name(i) or '':22s} x {c[0] - h[0]:+.3f}..{c[0] + h[0]:+.3f}  y {c[1] - h[1]:+.3f}..{c[1] + h[1]:+.3f}  z {c[2] - h[2]:.3f}..{c[2] + h[2]:.3f}")
for i in range(m.ngeom):
    if m.geom_bodyid[i] == m.body_name2id("akita_black_bowl_1_main") and m.geom_contype[i]: 
        R = d.geom_xmat[i].reshape(3, 3); h = np.abs(R) @ m.geom_size[i] if m.geom_type[i] == 6 else m.geom_size[i]; print("  椀の geom", m.geom_type[i], d.geom_xpos[i], h)

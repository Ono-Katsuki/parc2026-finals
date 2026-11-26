#!/usr/bin/env python3
"""★ 11/22 場面の什器と物の位置・大きさを読むだけ(方策なし)。usage: geo_probe.py <bddl...>"""
import sys, numpy as np
from libero.libero.envs import OffScreenRenderEnv
np.set_printoptions(precision=3, suppress=True)
for b in sys.argv[1:]:
    env = OffScreenRenderEnv(bddl_file_name=b, camera_heights=64, camera_widths=64); env.reset(); s = env.sim; m = s.model
    print(b.split("/")[-1])
    for i in range(m.nbody):
        n = m.body_id2name(i)
        if any(k in n for k in ("cabinet", "bowl", "drawer", "plate", "gripper0_eef")) and "robot" not in n: print(f"  body {n:45s} {s.data.body_xpos[i]}")
    for i in range(m.ngeom):
        n = m.geom_id2name(i) or ""; bn = m.body_id2name(m.geom_bodyid[i])
        if "cabinet" in bn and m.geom_contype[i]: 
            p = s.data.geom_xpos[i]; print(f"  geom {bn[:30]:30s} {n[:25]:25s} pos {p} size {m.geom_size[i]} top {p[2] + m.geom_size[i][2]:.3f}")
    print("  eef", s.data.site_xpos[m.site_name2id("gripper0_grip_site")]); env.close()

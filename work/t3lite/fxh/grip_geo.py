#!/usr/bin/env python3
"""★ 11/22 指の当たり判定の形を読むだけ: 全開のとき、手先の点(grip_site)から見た指・手のひらの geom の範囲(世界の軸。開始時の手首の向きでは指は y に閉じる)。
   usage: grip_geo.py <課題名>"""
import sys, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
env = TX.make_env(Path("work/t3_train") / f"{_av[1]}.bddl"); env.reset(); dim = env.robots[0].action_dim
for _ in range(12): o = env.step(np.r_[np.zeros(dim - 1), -1.0])[0]
m = env.sim.model; d = env.sim.data; g = d.site_xpos[m.site_name2id("gripper0_grip_site")].copy(); print("指の開き", o["robot0_gripper_qpos"], "手先", g)
for i in range(m.ngeom):
    bn = m.body_id2name(m.geom_bodyid[i]) or ""
    if "gripper0" not in bn or (m.geom_contype[i] == 0 and m.geom_conaffinity[i] == 0): continue
    R = d.geom_xmat[i].reshape(3, 3); t = m.geom_type[i]; s = m.geom_size[i]
    if t == 6: h = np.abs(R) @ s
    elif t == 7:   # mesh: 頂点から
        mid = m.geom_dataid[i]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]; V = m.mesh_vert[a:a + n] @ R.T + d.geom_xpos[i]; lo, hi = V.min(0) - g, V.max(0) - g
        print(f"  {bn[9:]:22s} mesh  x {lo[0] * 100:+5.1f}..{hi[0] * 100:+5.1f}  y {lo[1] * 100:+5.1f}..{hi[1] * 100:+5.1f}  z {lo[2] * 100:+5.1f}..{hi[2] * 100:+5.1f} cm"); continue
    else: h = np.full(3, s[0])
    c = d.geom_xpos[i] - g; print(f"  {bn[9:]:22s} type{t}  x {(c[0] - h[0]) * 100:+5.1f}..{(c[0] + h[0]) * 100:+5.1f}  y {(c[1] - h[1]) * 100:+5.1f}..{(c[1] + h[1]) * 100:+5.1f}  z {(c[2] - h[2]) * 100:+5.1f}..{(c[2] + h[2]) * 100:+5.1f} cm")
for i in range(m.ngeom):   # 指の本体の外側の面: 高さごとの |y| の最大(全開。閉じる分はそのまま内へ平行移動)
    if (m.body_id2name(m.geom_bodyid[i]) or "").endswith("rightfinger") and m.geom_type[i] == 7:
        R = d.geom_xmat[i].reshape(3, 3); mid = m.geom_dataid[i]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]; V = m.mesh_vert[a:a + n] @ R.T + d.geom_xpos[i] - g
        for z0 in np.arange(-1.0, 4.5, 0.5):
            S = V[(V[:, 2] * 100 >= z0) & (V[:, 2] * 100 < z0 + 0.5)]
            if len(S): print(f"  指の本体 z {z0:+.1f}..{z0 + .5:+.1f}cm: y {S[:, 1].min() * 100:.1f}..{S[:, 1].max() * 100:.1f}  x {S[:, 0].min() * 100:+.1f}..{S[:, 0].max() * 100:+.1f}  頂点 {len(S)}")

#!/usr/bin/env python3
"""★ 11/22 引き出しの中の椀の縁つまみを、頭と同じ形(手首を回さない・並進と指だけ・指は y に閉じる)の手続きで試す(方策なし・測定専用)。
   何が手を止めるか(止まった高さと接触)と、つまむ側(±y)・手のずらし(縁の壁の中心から y に何 cm 外へ)・降りる前の指の幅を変えたら持ち上がるかを見る。
   usage: drw_pinch.py <課題名> <状態の番号> <側 +1/-1> [外へのずらし cm=0] [降りる前の指の幅 m=0(全開)] [深さ cm=1.5] [手首の yaw 度=0(指は y に閉じる。90 で x)]
   出力 1 行: 止まった高さ(椀の原点から)・接触・椀の持ち上がり・ほかの物の最大の動き"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; k = int(_av[2]); side = float(_av[3]); ofs = float(_av[4]) / 100 if len(_av) > 4 else 0.0; prew = float(_av[5]) if len(_av) > 5 else 0.0; dep = float(_av[6]) / 100 if len(_av) > 6 else 0.015; yth = float(_av[7]) if len(_av) > 7 else 0.0
R, H = 0.053, 0.052   # 黒い椀の縁(rimgeo_u40 の実測: 壁の中ほどの半径・上端の高さ)
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); s = torch.load(f"work/t3_drw_init_h/{st}.pruned_init", weights_only=False)[k]
env.sim.set_state_from_flattened(np.asarray(s)); env.sim.forward(); m = env.sim.model; d = env.sim.data; dim = env.robots[0].action_dim
bid = m.body_name2id("akita_black_bowl_1_main"); o = env.step(np.r_[np.zeros(dim - 1), -1.0])[0]
B = d.body_xpos[bid].copy(); P0 = {kk: np.asarray(v).copy() for kk, v in o.items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk and "bowl" not in kk}
from scipy.spatial.transform import Rotation as Rt
q0 = np.asarray(o["robot0_eef_quat"], np.float64).copy(); hyf = lambda: float((Rt.from_quat(np.asarray(o["robot0_eef_quat"], np.float64)) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])
fa = np.array([-np.sin(np.radians(yth)), np.cos(np.radians(yth))])   # 指の閉じる向き(世界)
tgt = B + np.r_[side * (R + ofs) * fa, H - dep]; hov = B[2] + 0.15; n = [0]
def step(p, g, vmax=1.0):
    global o
    e = np.asarray(o["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax); o = env.step(np.r_[v, 0, 0, float(np.clip((((yth - hyf()) + 180.0) % 360.0 - 180.0) / 20.0, -0.3, 0.3)), g].astype(np.float32))[0]; n[0] += 1
    return np.asarray(o["robot0_eef_pos"]), float(o["robot0_gripper_qpos"][0])
def cons():
    cp = set()
    for i in range(d.ncon):
        c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
        r1, r2 = ("robot0" in b1 or "gripper0" in b1), ("robot0" in b2 or "gripper0" in b2)
        if r1 != r2: cp.add(((b1 if r1 else b2).replace("gripper0_", "")[:14], (b2 if r1 else b1)[-26:], (m.geom_id2name(c.geom2 if r1 else c.geom1) or "")[-12:]))
    return sorted(cp)
gp = lambda w: -1.0 if not prew else (1.0 if w > prew + .003 else -1.0 if w < prew - .003 else 0.0)
e, w = step([tgt[0], tgt[1], hov], -1)
for _ in range(60):
    e, w = step([tgt[0], tgt[1], hov], gp(w))
    if np.linalg.norm(e - [tgt[0], tgt[1], hov]) < 0.008 and (not prew or abs(w - prew) < .004) and abs(yth - hyf()) < 3: break
zp = e[2]; still = 0
for _ in range(60):
    e, w = step(tgt, gp(w), vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
    if e[2] <= tgt[2] + 0.004 or still >= 5: break
stop = e.copy(); C = cons(); wst = w
for _ in range(15): e, w = step(e, 1)
wc = w; z0 = float(d.body_xpos[bid][2]); Bc = d.body_xpos[bid].copy()
for _ in range(30): e, w = step([e[0], e[1], hov], 1, vmax=0.6)
rise = float(d.body_xpos[bid][2]) - z0; mv = max([float(np.abs(np.asarray(o[kk]) - v).sum()) for kk, v in P0.items()] or [0.0])
print(f"{st[:24]} #{k} yaw {yth:.0f}(実 {hyf():.0f}) 側 {side:+.0f} ずらし {ofs * 100:.1f}cm 幅 {prew or 0.04:.3f} 閉じる間の椀の動き {np.round((Bc[:2] - B[:2]) * 100, 1)} | 椀 y {B[1]:+.3f} 止まった高さ {100 * (stop[2] - B[2]):.1f}cm(狙い {100 * (H - dep):.1f}) 横の残り {np.round((stop[:2] - tgt[:2]) * 100, 1)} 指 {wst:.3f}→{wc:.3f} | 持ち上がり {rise * 100:.1f}cm ほかの物 {mv * 1000:.1f}mm | {n[0]} step | 接触 {C[:5]}")

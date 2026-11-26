#!/usr/bin/env python3
"""★ 11/22 引き出しの中の椀を、手首を回した縁つまみ(drw_pinch.py と同じ手続き・方策なし)で、状態 × つまむ側 × 手の寄せ の全部で試す(測定専用)。
   見たいもの: どの寄せ(椀の中心から手の中心まで d cm)なら、椀が引き出しのどこにあっても・どちらの側でも持ち上がるか。
   usage: drw_sweep.py <課題名> <yaw 度> <d cm の並び(カンマ)> [状態の上限=6]
   出力: 1 行 = 状態 × 側 × d(椀の x の引き出しの中心からのずれ・止まった高さ・持ち上がり・ほかの物・接触)と、d ごとの集計。印 DRW_SWEEP_DONE"""
import sys, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; yth = float(_av[2]); DS = [float(v) / 100 for v in _av[3].split(",")]; NMAX = 999; KS = [int(v) for v in _av[4].split(",")]; SDS = [float(v) for v in _av[5].split(",")]; RS = int(_av[6]) if len(_av) > 6 else -1
H, DEP = 0.052, 0.015   # 黒い椀の縁の上端の高さ・つまむ深さ(drw_pinch.py と同じ)
PERP = float(__import__("os").environ.get("DRW_PERP", "0")) / 100   # 指の向きと直角に手をずらす量 cm(yaw 90 のとき + = 世界の +y)。下段の引き出し(上の段の取っ手が椀の上に被る)用
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(__import__("os").environ.get("DRW_INIT", "work/t3_drw_init_h") + f"/{st}.pruned_init", weights_only=False)[:NMAX]   # DRW_INIT = init の置き場(下段の椀は work/t3_u55_init_h)
m = env.sim.model; d = env.sim.data; dim = env.robots[0].action_dim; bid = m.body_name2id("akita_black_bowl_1_main")
fa = np.array([-np.sin(np.radians(yth)), np.cos(np.radians(yth))])   # 指の閉じる向き(世界)
gx = [m.geom_id2name(g) or "" for g in range(m.ngeom)]


def walls():   # 上段の引き出しの側板(g14・g15)の内側の面 → 引き出しの中心(指の向きで見て)
    c = []
    for g in range(m.ngeom):
        if m.body_id2name(m.geom_bodyid[g]).endswith("cabinet_top") and gx[g].endswith(("g14", "g15")): c.append(d.geom_xpos[g][:2].copy())
    return np.mean(c, 0) if len(c) == 2 else None


def run(k, side, dd):
    global m, d
    if RS >= 0: env.seed(RS)
    env.reset(); m = env.sim.model; d = env.sim.data   # reset で sim が作り直される → 取り直す(古い d を読むと椀の位置が全部同じになる)
    env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward(); o = [env.step(np.r_[np.zeros(dim - 1), -1.0])[0]]
    B = d.body_xpos[bid].copy(); q0 = np.asarray(o[0]["robot0_eef_quat"], np.float64).copy(); n = [0]
    P0 = {kk: np.asarray(v).copy() for kk, v in o[0].items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk and "bowl" not in kk}
    hyf = lambda: float((Rt.from_quat(np.asarray(o[0]["robot0_eef_quat"], np.float64)) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])
    tgt = B + np.r_[side * dd * fa + PERP * np.array([fa[1], -fa[0]]), H - DEP]; hov = B[2] + 0.15; wc = walls(); off = float((B[:2] - wc) @ fa) if wc is not None else float("nan")

    def step(p, g, vmax=1.0):
        e = np.asarray(o[0]["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax)
        o[0] = env.step(np.r_[v, 0, 0, float(np.clip((((yth - hyf()) + 180.0) % 360.0 - 180.0) / 20.0, -0.3, 0.3)), g].astype(np.float32))[0]; n[0] += 1
        return np.asarray(o[0]["robot0_eef_pos"]), float(o[0]["robot0_gripper_qpos"][0])

    def cons():
        r = set()
        for i in range(d.ncon):
            c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
            for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
                if ("finger" in a or "hand" in a or "gripper" in a or "robot0" in a) and "bowl" not in b and "finger" not in b and "hand" not in b and "gripper" not in b and "robot0" not in b: r.add((a[-11:], (b[-14:], gx[g][-4:])))
        return sorted(r)

    e, w = step([tgt[0], tgt[1], hov], -1)
    for _ in range(70):
        e, w = step([tgt[0], tgt[1], hov], -1)
        if np.linalg.norm(e - [tgt[0], tgt[1], hov]) < 0.008 and abs(yth - hyf()) < 3: break
    zp = e[2]; still = 0
    for _ in range(60):
        e, w = step(tgt, -1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
        if e[2] <= tgt[2] + 0.004 or still >= 5: break
    stop = e.copy(); C = cons()
    def bcon():
        r = set()
        for i in range(d.ncon):
            c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
            for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
                if "bowl" in a and "bowl" not in b: r.add(b[-16:] + ":" + gx[g][-4:])
        return sorted(r)
    Cb0 = bcon(); cab = d.body_xpos[m.body_name2id([m.body_id2name(b) for b in range(m.nbody) if (m.body_id2name(b) or "").endswith("cabinet_top")][0])].copy()
    for _ in range(15): e, w = step(e, 1)
    Cb1 = bcon(); w1 = w; e1 = e.copy()
    Bc = d.body_xpos[bid].copy(); z0 = float(Bc[2])
    zt = []; Cl = set()
    for _ in range(30): e, w = step([e[0], e[1], hov], 1, vmax=0.6); zt.append(float(d.body_xpos[bid][2]) - z0); Cl |= set(bcon())
    rise = float(d.body_xpos[bid][2]) - z0; mv = max([float(np.linalg.norm(np.asarray(o[0][kk]) - v)) for kk, v in P0.items()] or [0.0])
    ok = rise > 0.05 and mv < 0.001
    print(f"  #{k} 側 {side:+.0f} d {dd * 100:.1f} | 椀のずれ(中心から・指の向き) {off * 100:+.1f}cm | 止まり {100 * (stop[2] - B[2]):.1f}cm(狙い {100 * (H - DEP):.1f}) 閉じる間の椀 {np.round((Bc[:2] - B[:2]) * 100, 1)} "
          f"持ち上がり {rise * 100:.1f}cm ほか {mv * 1000:.1f}mm {n[0]} step {'✔' if ok else '✗'} {C[:3]}", flush=True)
    print(f"      椀 {np.round(B, 3)} 引き出し(上段の箱) {np.round(cab, 3)} 椀−箱 {np.round((B - cab)[:2] * 100, 1)} | 閉じる前に椀に触れる {Cb0} 閉じた後 {Cb1} 指の開き {w1:.4f} 手 {np.round(e1, 3)} | 持ち上げ中の椀の高さ {np.round(np.array(zt)[[2, 5, 9, 14, 29]] * 100, 1)} 触れた {sorted(Cl)}", flush=True)
    return ok, off


T = {}
for k in KS:
    for dd in DS:
        for side in SDS:
            ok, off = run(k, side, dd); T.setdefault(dd, []).append((ok, side, off))
print(st[:60], f"yaw {yth:.0f} 状態 {len(S)}")
for dd, v in T.items():
    best = sum(any(ok for ok, sd, _ in v[i:i + 2]) for i in range(0, len(v), 2))
    room = sum(ok for ok, sd, off in v if sd * off < 0); near = sum(ok for ok, sd, off in v if sd > 0)
    print(f"  d {dd * 100:.1f}cm: 側 +1 {near}/{len(v) // 2}・側 −1 {sum(ok for ok, sd, _ in v if sd < 0)}/{len(v) // 2}・広い側(引き出しの中心の側に手){room}/{len(v) // 2}・どちらかで {best}/{len(v) // 2}")
print("DRW_SWEEP_DONE")

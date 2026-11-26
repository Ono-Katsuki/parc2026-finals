#!/usr/bin/env python3
"""★ 11/22 開いた引き出しの中の「椀でない物」(バター・プリン・ワイン瓶など): 真上から中心を掴む今の動きが、どの高さで何につかえるか・手首を回すと掴めるかを、方策なしで見る(測定専用)。
   動機: 学習外(u951)の E_KITCHEN_SCENE10 のバター/プリンを引き出しから出す 6 本は、手が物の真上 +6.8〜+9.7cm(z 1.14〜1.17)で止まって空を掴む(素の通しのログ)。
        椀は「指を引き出しの幅の向きに閉じる」と掴めた(drw_sweep.py)。同じことが椀でない物でも言えるかを確かめる。
   手続き: 物の真上へ行き手首を Y 度へ回す → 物の中心 + dz の高さへ降りる(止まったらそこまで)→ 閉じる → 持ち上げる。
   usage: drw_obj_probe.py <課題名> <物の body 名> <形の並び "Y:dz,Y:dz,..."(Y 度・dz cm = 物の中心から手先の狙いの高さ)> [状態の上限=8]
          環境変数 DRW_INIT = init の置き場(既定 work/t3_u55_train_init = 学習側の配置。物差しの配置は使わない)
   出力: 最初に物の形(geom の大きさ・向き)と引き出しの板の位置、あとは 1 行 = 状態 × 形。印 DRW_OBJ_PROBE_DONE"""
import sys, os, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; BN = _av[2]; MODES = [tuple(float(v) for v in s.split(":")) for s in _av[3].split(",")]; NMAX = int(_av[4]) if len(_av) > 4 else 8
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(os.environ.get("DRW_INIT", "work/t3_u55_train_init") + f"/{st}.pruned_init", weights_only=False)[:NMAX]
m = env.sim.model; d = env.sim.data; dim = env.robots[0].action_dim; bid = m.body_name2id(BN)
rob = lambda nm: ("finger" in nm or "hand" in nm or "gripper" in nm or "robot0" in nm)


def shape():
    gx = [m.geom_id2name(g) or "" for g in range(m.ngeom)]; own = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
    P = np.array([d.geom_xpos[g] for g in own]); E = np.array([np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g] for g in own]) if own else np.zeros((0, 3))
    if len(own): lo = (P - E).min(0); hi = (P + E).max(0); print(f"物 {BN} 中心 {np.round(d.body_xpos[bid], 3)} 外形(世界の箱) x {lo[0]:+.3f}〜{hi[0]:+.3f} y {lo[1]:+.3f}〜{hi[1]:+.3f} z {lo[2]:.3f}〜{hi[2]:.3f} = 大きさ {np.round((hi - lo) * 100, 1)}cm・yaw {Rt.from_matrix(d.body_xmat[bid].reshape(3, 3)).as_euler('xyz', degrees=True)[2]:+.0f}度")
    for g in range(m.ngeom):
        bn = m.body_id2name(m.geom_bodyid[g]) or ""
        if "cabinet" in bn and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
            p = d.geom_xpos[g]; ext = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            if abs(p[0] - d.body_xpos[bid][0]) < 0.25 and abs(p[1] - d.body_xpos[bid][1]) < 0.25 and p[2] + ext[2] > d.body_xpos[bid][2] - 0.03:
                print(f"  {bn[-20:]:20s} {gx[g][-6:]:6s} x {p[0] - ext[0]:+.3f}〜{p[0] + ext[0]:+.3f} y {p[1] - ext[1]:+.3f}〜{p[1] + ext[1]:+.3f} z {p[2] - ext[2]:.3f}〜{p[2] + ext[2]:.3f}")


def cons(kind):
    gx = [m.geom_id2name(g) or "" for g in range(m.ngeom)]; r = set(); key = BN[:-5]
    for i in range(d.ncon):
        c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
        for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
            if kind == "hand" and rob(a) and key not in b and not rob(b): r.add((a[-9:], b[-12:], gx[g][-4:]))
    return sorted(r)


def run(k, Y, dz, first):
    global m, d
    env.reset(); m = env.sim.model; d = env.sim.data
    env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward(); o = [env.step(np.r_[np.zeros(dim - 1), -1.0])[0]]
    B = d.body_xpos[bid].copy(); q0 = np.asarray(o[0]["robot0_eef_quat"], np.float64).copy(); n = [0]
    for _ in range(3): o[0] = env.step(np.r_[np.zeros(dim - 1), -1.0])[0]
    if float(np.linalg.norm(d.body_xpos[bid] - B)) > 0.002: print(f"  #{k} 物が静止していない({np.round((d.body_xpos[bid] - B) * 100, 1)}cm)→ 除く", flush=True); return None
    if first: shape()
    P0 = {kk: np.asarray(v).copy() for kk, v in o[0].items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk and BN[:-5] not in kk}
    hyf = lambda: float((Rt.from_quat(np.asarray(o[0]["robot0_eef_quat"], np.float64)) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])
    tgt = B + np.r_[0, 0, dz]; hov = B[2] + 0.15

    def step(p, g, vmax=1.0):
        e = np.asarray(o[0]["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax)
        o[0] = env.step(np.r_[v, 0, 0, float(np.clip((((Y - hyf()) + 180.0) % 360.0 - 180.0) / 20.0, -0.3, 0.3)), g].astype(np.float32))[0]; n[0] += 1
        return np.asarray(o[0]["robot0_eef_pos"]), float(o[0]["robot0_gripper_qpos"][0])

    hp = np.r_[tgt[:2], hov]; e, w = step(hp, -1)
    for _ in range(80):
        e, w = step(hp, -1)
        if np.linalg.norm(e - hp) < 0.008 and abs(((Y - hyf()) + 180.0) % 360.0 - 180.0) < 3: break
    zp = e[2]; still = 0
    for _ in range(70):
        e, w = step(np.r_[tgt[:2], max(tgt[2], e[2] - 0.03)], -1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
        if e[2] <= tgt[2] + 0.004 or still >= 5: break
    stop = e.copy(); C = cons("hand")
    for _ in range(15): e, w = step(e, 1)
    z0 = float(d.body_xpos[bid][2]); wc = w
    for _ in range(40):
        e, w = step(np.r_[e[:2], min(hov, e[2] + 0.03)], 1, vmax=0.6)
        if e[2] >= hov - 0.01: break
    rise = float(d.body_xpos[bid][2]) - z0; mv = max([float(np.linalg.norm(np.asarray(o[0][kk]) - v)) for kk, v in P0.items()] or [0.0]); ok = rise > 0.05 and mv < 0.001
    print(f"  #{k} Y {Y:.0f} dz {dz * 100:+.1f} | 物 {np.round(B, 3)} | 止まり 物の中心 {100 * (stop[2] - B[2]):+.1f}cm(手 z {stop[2]:.3f}) 閉じた幅 {wc:.4f} 持ち上がり {rise * 100:.1f}cm ほか {mv * 1000:.1f}mm {n[0]} step {'✔' if ok else '✗'} 手× {C[:3]}", flush=True)
    return ok


T = {}; first = True
for k in range(len(S)):
    for (Y, dz) in MODES:
        r = run(k, Y, dz / 100, first); first = False
        if r is not None: T.setdefault((Y, dz), []).append(r)
print(st[:70], BN)
for md, v in T.items(): print(f"  Y {md[0]:.0f} dz {md[1]:+.1f}: {sum(v)}/{len(v)}")
print("DRW_OBJ_PROBE_DONE")

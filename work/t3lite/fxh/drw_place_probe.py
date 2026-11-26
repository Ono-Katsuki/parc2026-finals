#!/usr/bin/env python3
"""★ 11/22 引き出しから出した椀を置き場へ降ろすとき、何がつかえるかを見る(測定専用・方策なし)。
   動機: 学習した網の版(kzs15fdcgy)の全重ね通しで、椀を 15〜16cm 持ち上げて置き場の真上へ運んだのに、手が z 1.107(置く高さの 14cm 上)で止まり、
        300 step まで置けない回が 3 本(A_SCENE10#1・A_SCENE1#0・#3)。y を 3cm 先へずらした回は降り切れた。
   やること: drw_sweep.py と同じ手続きで椀を回してつまみ、椀の中心を「置き場 + (dx, dy)」の真上へ運んで降ろす。止まった高さ・そのときの接触(椀 × ほか・手 × ほか)・
            開いたあとの椀の位置と傾き・課題の成功判定を、ずらしごとに 1 行。最初に、開いた引き出しの板・取っ手の位置を出す。
   usage: drw_place_probe.py <課題名> <状態の番号> <つまむ側 ±1> <置き場の x,y m> <dy cm の並び(カンマ)> [dx cm=0]
   印 DRW_PLACE_PROBE_DONE"""
import sys, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; K = int(_av[2]); side = float(_av[3]); TG = np.array([float(v) for v in _av[4].split(",")]); DYS = [float(v) / 100 for v in _av[5].split(",")]; DX = float(_av[6]) / 100 if len(_av) > 6 else 0.0
yth, dd, H, DEP = 90.0, 0.026, 0.052, 0.015
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(__import__("os").environ.get("DRW_INIT", "work/t3_drw_init_h") + f"/{st}.pruned_init", weights_only=False)
m = env.sim.model; d = env.sim.data; dim = env.robots[0].action_dim; bid = m.body_name2id("akita_black_bowl_1_main")
fa = np.array([-np.sin(np.radians(yth)), np.cos(np.radians(yth))])


def names():
    return [m.geom_id2name(g) or "" for g in range(m.ngeom)]


def cons(kind):   # kind = "bowl": 椀 × (手・椀でない物) / "hand": 手 × (椀でない物)
    gx = names(); r = set()
    for i in range(d.ncon):
        c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
        for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
            rob = lambda n: ("finger" in n or "hand" in n or "gripper" in n or "robot0" in n)
            if kind == "bowl" and "bowl" in a and not rob(b) and "bowl" not in b: r.add((b[-16:], gx[g][-5:]))
            if kind == "hand" and rob(a) and "bowl" not in b and not rob(b): r.add((a[-11:], b[-16:], gx[g][-5:]))
    return sorted(r)


def run(dy, first):
    global m, d
    env.reset(); m = env.sim.model; d = env.sim.data
    env.sim.set_state_from_flattened(np.asarray(S[K])); env.sim.forward(); o = [env.step(np.r_[np.zeros(dim - 1), -1.0])[0]]
    B = d.body_xpos[bid].copy(); q0 = np.asarray(o[0]["robot0_eef_quat"], np.float64).copy(); n = [0]
    if first:
        gx = names(); print(f"椀 {np.round(B, 3)} 置き場 {TG}")
        for g in range(m.ngeom):
            bn = m.body_id2name(m.geom_bodyid[g]) or ""
            if "cabinet" in bn and ("top" in bn or "handle" in gx[g]) and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
                p = d.geom_xpos[g]; sz = m.geom_size[g]; R = d.geom_xmat[g].reshape(3, 3); ext = np.abs(R) @ sz
                print(f"  {bn[-18:]:18s} {gx[g][-6:]:6s} 中心 {np.round(p, 3)} 半分の大きさ(世界) {np.round(ext, 3)} → y {p[1] - ext[1]:+.3f}〜{p[1] + ext[1]:+.3f} z 上端 {p[2] + ext[2]:.3f}")
    hyf = lambda: float((Rt.from_quat(np.asarray(o[0]["robot0_eef_quat"], np.float64)) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])
    tgt = B + np.r_[side * dd * fa, H - DEP]; hov = B[2] + 0.17

    def step(p, g, vmax=1.0):
        e = np.asarray(o[0]["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax)
        o[0] = env.step(np.r_[v, 0, 0, float(np.clip((((yth - hyf()) + 180.0) % 360.0 - 180.0) / 20.0, -0.3, 0.3)), g].astype(np.float32))[0]; n[0] += 1
        return np.asarray(o[0]["robot0_eef_pos"]), float(o[0]["robot0_gripper_qpos"][0])

    e, w = step([tgt[0], tgt[1], hov], -1)
    for _ in range(70):
        e, w = step([tgt[0], tgt[1], hov], -1)
        if np.linalg.norm(e - [tgt[0], tgt[1], hov]) < 0.008 and abs(yth - hyf()) < 3: break
    zp = e[2]; still = 0
    for _ in range(60):
        e, w = step(tgt, -1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
        if e[2] <= tgt[2] + 0.004 or still >= 5: break
    for _ in range(15): e, w = step(e, 1)
    z0 = float(d.body_xpos[bid][2])
    for _ in range(30): e, w = step([e[0], e[1], hov], 1, vmax=0.6)
    rise = float(d.body_xpos[bid][2]) - z0
    if rise < 0.05: print(f"  dy {dy * 100:+.1f}: 持ち上がらない({rise * 100:.1f}cm)"); return
    for _ in range(80):   # 椀の中心を置き場 + (DX, dy) の真上へ
        bp = d.body_xpos[bid]; g = np.r_[TG[0] + DX + e[0] - bp[0], TG[1] + dy + e[1] - bp[1], hov]; e, w = step(g, 1, vmax=0.8)
        if np.linalg.norm((d.body_xpos[bid][:2] - TG - [DX, dy])) < 0.006: break
    zpl = 0.90 + (e[2] - float(d.body_xpos[bid][2])); zp = e[2]; still = 0; stall = None; seen = {}; nd = 0; okz = None   # 卓の面 0.898 の少し上まで
    for _ in range(90):
        e, w = step([e[0], e[1], zpl], 1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]; nd += 1
        for c in cons("bowl"): seen.setdefault(c, round(float(d.body_xpos[bid][2]), 3))   # 降ろす間に椀が触れた物(手を除く)と、最初に触れたときの椀の高さ
        if okz is None and bool(env.check_success()): okz = round(float(d.body_xpos[bid][2]), 3)   # 持ったまま成功判定が立った椀の高さ
        if e[2] <= zpl + 0.01: break
        if still >= 5: stall = (float(e[2]), cons("bowl"), cons("hand")); break
    print(f"    降ろし {nd} step・触れた物(最初の椀 z) {sorted(seen.items(), key=lambda kv: -kv[1])[:5]}・持ったまま成功が立った椀 z {okz}")
    bz = float(d.body_xpos[bid][2]); ok0 = bool(env.check_success()) if hasattr(env, "check_success") else None
    for _ in range(20): e, w = step(e, -1)
    for _ in range(15): e, w = step([e[0], e[1], e[2] + 0.1], -1)
    bp = d.body_xpos[bid].copy(); up = float(d.body_xmat[bid].reshape(3, 3)[2, 2]); ok1 = bool(env.check_success()) if hasattr(env, "check_success") else None
    print(f"  dy {dy * 100:+.1f}cm: 手の止まり z {e[2] if stall is None else stall[0]:.3f}{'(つかえ)' if stall else '(降り切り)'} 椀 z {bz:.3f} 開く前の成功 {ok0} | 開いたあと 椀 {np.round(bp, 3)} 置き場から {100 * np.linalg.norm(bp[:2] - TG):.1f}cm 傾き {np.degrees(np.arccos(np.clip(up, -1, 1))):.0f}度 成功 {ok1} {n[0]} step"
          + (f"\n      つかえの接触 椀× {stall[1][:4]} 手× {stall[2][:4]}" if stall else ""), flush=True)


for i, dy in enumerate(DYS): run(dy, i == 0)
print("DRW_PLACE_PROBE_DONE")

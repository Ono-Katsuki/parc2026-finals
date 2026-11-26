#!/usr/bin/env python3
"""★ 11/22 引き出しの中の椀: 「掴めているのに持ち上がらない」(椀が奥 = 戸棚の側に寄った状態。真上に上げると椀の縁が戸棚の本体に当たって外れる)の対策を、方策なしで掃引する(測定専用)。
   drw_sweep.py と同じ手続き(手首を回して縁をつまむ・側は「手は引き出しの中心の側」の決まり)に、2 つの形を足した:
     傾き k: 降りる・上がるを斜めにする(高さ 1 につき手前(引き出しの開く向き)へ k)。サーバでは頭の座標をせん断するのと同じ動き(頭は真上から降りて真上へ上げているつもり)。
     斜めの向き Y(度・90 未満): 指を斜めに閉じ、手を椀の「中心の側 かつ 手前」に置く(閉じる間に椀が手前へ寄る)。
   usage: drw_sweep2.py <課題名> <形の並び "Y:k:d,Y:k:d,..."(Y 度・k・d cm)> [状態の上限=16]   環境変数 DRW_INIT = init の置き場(既定 work/t3_drw_init_tr)
          DRW_DEPTH_MAX(cm)= これより手前の回は飛ばす(奥の状態だけ)・DRW_REP = 1 状態あたりの reset の回数(戸棚の位置は reset ごとに変わる)・DRW_PAIR=1 = 同じ(状態・回)の中では固定具の位置を 1 つ目の reset のものに合わせる(形どうしが対になる。np.random の seed(DRW_SEED)では揃わなかった)。椀が静止していない回(戸棚と重なって弾かれる init)は除いて数える
   出力: 1 行 = 状態 × 形(椀の位置 = 引き出しの中心から x・手前向きを + とした奥行き、止まった高さ、持ち上がり、ほかの物、接触)と、形ごとの集計。印 DRW_SWEEP2_DONE"""
import sys, os, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=3, suppress=True)
st = _av[1]; MODES = [tuple(float(v) for v in s.split(":")) for s in _av[2].split(",")]; NMAX = int(_av[3]) if len(_av) > 3 else 16
H, DEP = 0.052, 0.015
DMAX = float(os.environ["DRW_DEPTH_MAX"]) if os.environ.get("DRW_DEPTH_MAX") else None; REP = int(os.environ.get("DRW_REP", "1")); SEED = int(os.environ["DRW_SEED"]) if os.environ.get("DRW_SEED") else None; PAIR = bool(os.environ.get("DRW_PAIR")); CAB = {}   # 奥行きの上限(cm。これより手前の回は飛ばす)・1 状態あたりの reset の回数
env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(os.environ.get("DRW_INIT", "work/t3_drw_init_tr") + f"/{st}.pruned_init", weights_only=False)[:NMAX]
m = env.sim.model; d = env.sim.data; dim = env.robots[0].action_dim; bid = m.body_name2id("akita_black_bowl_1_main")


def geo():   # 上段の引き出しの中心(側板 g14・g15 の中点)と、開く向き(y の符号。箱の中で中心から y に一番遠い板 = 前板・取っ手の側)
    gx = [m.geom_id2name(g) or "" for g in range(m.ngeom)]; c = []; far = (0.0, 0.0)
    for g in range(m.ngeom):
        if (m.body_id2name(m.geom_bodyid[g]) or "").endswith("cabinet_top") and gx[g].endswith(("g14", "g15")): c.append(d.geom_xpos[g][:2].copy())
    wc = np.mean(c, 0)
    for g in range(m.ngeom):
        if (m.body_id2name(m.geom_bodyid[g]) or "").endswith("cabinet_top"):
            dy = float(d.geom_xpos[g][1] - wc[1])
            if abs(dy) > abs(far[0]): far = (dy, g)
    return wc, (1.0 if far[0] > 0 else -1.0), gx


def run(k, Y, sh, dd, rep=0):
    global m, d
    if SEED is not None: env.seed(SEED * 100000 + 1000 * rep + k)   # 同じ(状態・回)の中では形を変えても戸棚の位置が同じ → 形どうしを対で比べられる
    env.reset(); m = env.sim.model; d = env.sim.data
    if PAIR:   # 同じ(状態・回)の 2 つ目からの形は、1 つ目の reset で決まった固定具の位置(model の body_pos。set_state では戻らない)に合わせる → 形どうしが対になる
        if (rep, k) in CAB: m.body_pos[:] = CAB[(rep, k)][0]; m.body_quat[:] = CAB[(rep, k)][1]
        else: CAB[(rep, k)] = (m.body_pos.copy(), m.body_quat.copy())
    env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward(); o = [env.step(np.r_[np.zeros(dim - 1), -1.0])[0]]
    B = d.body_xpos[bid].copy(); q0 = np.asarray(o[0]["robot0_eef_quat"], np.float64).copy(); n = [0]; wc, oy, gx = geo()
    dx = float(B[0] - wc[0]); dep = float((B[1] - wc[1]) * oy)   # 奥行き: + = 手前(開く向き)
    if DMAX is not None and dep * 100 > DMAX: return None   # 奥の状態だけを見る回(戸棚は reset の乱数で y に ±1.4cm 動く → 同じ状態でも reset ごとに奥行きが変わる)
    for _ in range(3): o[0] = env.step(np.r_[np.zeros(dim - 1), -1.0])[0]
    if float(np.linalg.norm(d.body_xpos[bid] - B)) > 0.002: print(f"  #{k} 椀が静止していない(動かした戸棚と重なって弾かれる init)→ 除く", flush=True); return "ej"
    P0 = {kk: np.asarray(v).copy() for kk, v in o[0].items() if kk.endswith("_pos") and not kk.startswith("robot0") and "_to_" not in kk and "bowl" not in kk}
    sx = -1.0 if dx >= 0 else 1.0   # 手は引き出しの中心の側
    u = np.array([sx * np.sin(np.radians(Y)), oy * np.cos(np.radians(Y))]) if Y < 89.5 else np.array([sx, 0.0])   # 椀の中心から手の中心への向き
    fa = u if u[1] > 0 or (abs(u[1]) < 1e-9 and u[0] < 0) else -u; yth = float(np.degrees(np.arctan2(-fa[0], fa[1])))   # 指の閉じる向き = (−sin θ, cos θ)、|θ| ≤ 90
    out = np.array([0.0, oy]); tgt = B + np.r_[dd * u, H - DEP]; hov = B[2] + 0.15
    line = lambda z: np.r_[tgt[:2] + sh * (z - tgt[2]) * out, z]   # 斜めの道(傾き 0 なら真上)
    hyf = lambda: float((Rt.from_quat(np.asarray(o[0]["robot0_eef_quat"], np.float64)) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])

    def step(p, g, vmax=1.0):
        e = np.asarray(o[0]["robot0_eef_pos"]); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax)
        o[0] = env.step(np.r_[v, 0, 0, float(np.clip((((yth - hyf()) + 180.0) % 360.0 - 180.0) / 20.0, -0.3, 0.3)), g].astype(np.float32))[0]; n[0] += 1
        return np.asarray(o[0]["robot0_eef_pos"]), float(o[0]["robot0_gripper_qpos"][0])

    def cons(kind):
        r = set(); rob = lambda nm: ("finger" in nm or "hand" in nm or "gripper" in nm or "robot0" in nm)
        for i in range(d.ncon):
            c = d.contact[i]; b1 = m.body_id2name(m.geom_bodyid[c.geom1]) or ""; b2 = m.body_id2name(m.geom_bodyid[c.geom2]) or ""
            for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
                if kind == "hand" and rob(a) and "bowl" not in b and not rob(b): r.add((b[-12:], gx[g][-4:]))
                if kind == "bowl" and "bowl" in a and not rob(b) and "bowl" not in b: r.add((b[-12:], gx[g][-4:]))
        return sorted(r)

    hp = line(hov); e, w = step(hp, -1)
    for _ in range(80):
        e, w = step(hp, -1)
        if np.linalg.norm(e - hp) < 0.008 and abs(((yth - hyf()) + 180.0) % 360.0 - 180.0) < 3: break
    zp = e[2]; still = 0
    for _ in range(70):
        e, w = step(line(max(tgt[2], e[2] - 0.03)), -1, vmax=0.5); still = still + 1 if abs(e[2] - zp) < 3e-4 else 0; zp = e[2]
        if e[2] <= tgt[2] + 0.004 or still >= 5: break
    stop = e.copy(); C = cons("hand")
    for _ in range(15): e, w = step(e, 1)
    Bc = d.body_xpos[bid].copy(); z0 = float(Bc[2]); ec = e.copy(); seen = {}
    for _ in range(40):
        zt = min(hov, e[2] + 0.03); e, w = step(np.r_[ec[:2] + sh * (zt - ec[2]) * out, zt], 1, vmax=0.6)
        for c in cons("bowl"): seen.setdefault(c, round(100 * (float(d.body_xpos[bid][2]) - z0), 1))
        if e[2] >= hov - 0.01: break
    rise = float(d.body_xpos[bid][2]) - z0; mv = max([float(np.linalg.norm(np.asarray(o[0][kk]) - v)) for kk, v in P0.items()] or [0.0])
    ok = rise > 0.05 and mv < 0.001
    print(f"  #{k} Y {Y:.0f} k {sh:.1f} d {dd * 100:.1f} | 椀 x {dx * 100:+.1f} 奥行き {dep * 100:+.1f}cm yaw {yth:+.0f} | 止まり {100 * (stop[2] - B[2]):.1f}cm(狙い {100 * (H - DEP):.1f}) 閉じる間の椀 {np.round((Bc[:2] - B[:2]) * 100, 1)} "
          f"持ち上がり {rise * 100:.1f}cm ほか {mv * 1000:.1f}mm {n[0]} step {'✔' if ok else '✗'} 手× {C[:2]} 椀×(上がる間) {sorted(seen.items(), key=lambda kv: kv[1])[:3]}", flush=True)
    return ok, dx, dep


T = {}; NE = 0; NS = 0
for rep in range(REP):
    for k in range(len(S)):
        for (Y, sh, dd) in MODES:
            r = run(k, Y, sh, dd / 100, rep)
            if r is None: NS += 1; continue
            if r == "ej": NE += 1; continue
            T.setdefault((Y, sh, dd), []).append(r)
print(f"弾かれる init で除いた回 {NE}・奥行きで飛ばした回 {NS}")
print(st[:60], f"状態 {len(S)}")
for md, v in T.items():
    deep = [ok for ok, dx, dep in v if dep < -0.019]; mid = [ok for ok, dx, dep in v if -0.019 <= dep < 0.01]; fr = [ok for ok, dx, dep in v if dep >= 0.01]
    print(f"  Y {md[0]:.0f} k {md[1]:.1f} d {md[2]:.1f}: {sum(ok for ok, _, _ in v)}/{len(v)} | 奥(−1.9cm より奥){sum(deep)}/{len(deep)}・中 {sum(mid)}/{len(mid)}・手前(+1cm より前){sum(fr)}/{len(fr)}")
print("DRW_SWEEP2_DONE")

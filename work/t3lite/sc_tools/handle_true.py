#!/usr/bin/env python3
"""測定専用(方策なし): 物差しの init ごとに、マグの取っ手の向きの真値を実物の形から出す。
   筒の軸(縁の 8mm 下の壁の中点の円)から外へ、高さを変えながら 5 度刻みで外面までの距離を測り、いちばん外に張り出した向き = 取っ手。
   あわせて body の原点 − 軸の向き・距離、body の回転行列から見た取っ手の向き(body の座標で一定のはず)を出す。
   usage: handle_true.py <bddl> <init ファイル> <物の body 名(…_main)> [init の数=10] [--cond-seed 951 は使わない: 物の配置は init だけで決まる]"""
import sys, numpy as np, mujoco as mj, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
env = TX.make_env(Path(_av[1])); env.reset(); S = torch.load(_av[2], weights_only=False); BN = _av[3]; N = int(_av[4]) if len(_av) > 4 else 10
dim = env.robots[0].action_dim
for k in range(min(N, len(S))):
    env.reset(); env.sim.set_state_from_flattened(np.asarray(S[k])); env.sim.forward()
    for _ in range(10): env.step(np.zeros(dim))
    M = env.sim.model._model; D = env.sim.data._data; b = mj.mj_name2id(M, mj.mjtObj.mjOBJ_BODY, BN); root = M.body_rootid[b]
    gs = [g for g in range(M.ngeom) if M.body_rootid[M.geom_bodyid[g]] == root and M.geom_contype[g] + M.geom_conaffinity[g] > 0]
    def ray(p, v):
        bd = -1.0
        for g in gs:
            dd = mj.mj_rayMesh(M, D, g, p, v, None) if M.geom_type[g] == 7 else mj.mju_rayGeom(D.geom_xpos[g], D.geom_xmat[g], M.geom_size[g], p, v, int(M.geom_type[g]), None)
            if dd >= 0 and (bd < 0 or dd < bd): bd = dd
        return bd
    org = D.xpos[b].copy(); R = D.xmat[b].reshape(3, 3).copy()
    zt = max(org[2] + .2 - d for d in [ray(np.r_[org[:2] + np.r_[dx, dy], org[2] + .2], np.r_[0, 0, -1.0]) for dx in np.arange(-.05, .051, .01) for dy in np.arange(-.05, .051, .01)] if d >= 0)
    ax = org[:2].copy(); rho = 0.0; n = 0
    for _ in range(6):
        P = []
        for deg in range(0, 360, 15):
            u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]; p = np.r_[ax, zt - .008]; i = ray(p, u); o = ray(p + .12 * u, -u)
            if i >= 0 and o >= 0 and .12 - o - i < .02 and .12 - o > i: P.append(ax + u[:2] * (i + .12 - o) / 2)
        n = len(P)
        if n < 6: break
        P = np.array(P); sol = np.linalg.lstsq(np.c_[2 * P, np.ones(n)], (P ** 2).sum(1), rcond=None)[0]; ax = sol[:2]; rho = float(np.sqrt(max(sol[2] + ax @ ax, 0)))
    best = (0, 0, 0)
    for h in np.arange(.006, .09, .006):
        for deg in range(0, 360, 5):
            u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]; o = ray(np.r_[ax, zt - h] + .15 * u, -u)
            if o >= 0 and .15 - o > best[0]: best = (.15 - o, deg, h)
    d = org[:2] - ax; hw = np.r_[np.cos(np.radians(best[1])), np.sin(np.radians(best[1])), 0]; hb = R.T @ hw; ob = R.T @ np.r_[d, 0]
    print(f"init {k}: 点 {n} 半径 {rho*1000:.1f} | 原点−軸 {np.hypot(*d)*1000:.1f}mm 向き {np.degrees(np.arctan2(d[1], d[0])):.0f}° | 取っ手(張り出し {best[0]*1000:.0f}mm・縁の下 {best[2]*1000:.0f}mm) 向き {best[1]}° | body の yaw(xmat[1,0],[0,0]) {np.degrees(np.arctan2(R[1,0], R[0,0])):.0f}° 上向きの軸 R[2,:]={np.round(R[2], 2).tolist()} | body 座標の取っ手 {np.round(hb, 2).tolist()} 原点−軸 {np.round(ob*1000, 1).tolist()}", flush=True)

#!/usr/bin/env python3
"""物差しの init ごとに、縁つまみの物の「筒の軸」(縁の 8mm 下の壁の中点に円を当てた中心)と body の原点のずれを出す(測定専用・方策なし)。
   usage: axis_prof.py <bddl> <init ファイル> <物の body 名(…_main)> [init の数=10]"""
import sys, numpy as np, mujoco as mj, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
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
    V = []
    for g in gs:
        Rg = D.geom_xmat[g].reshape(3, 3); pg = D.geom_xpos[g]
        if M.geom_type[g] == 7: mid = M.geom_dataid[g]; a0, n0 = M.mesh_vertadr[mid], M.mesh_vertnum[mid]; V.append(M.mesh_vert[a0:a0 + n0] @ Rg.T + pg)
        elif M.geom_type[g] == 6: V.append((np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * M.geom_size[g]) @ Rg.T + pg)
    V = np.concatenate(V); c = V[:, :2].mean(0); ztop = float(V[:, 2].max()); o = D.xpos[b].copy(); Rb = D.xmat[b].reshape(3, 3)
    tilt = np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))); yaw = np.degrees(np.arctan2(Rb[1, 0], Rb[0, 0])); ax = c.copy()
    for it in range(6):   # 中心から 24 方位へ光線(内面)+ 外から内へ(外面)→ 壁の中点に円を当てる
        P = []; Rm = []
        for deg in range(0, 360, 15):
            u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]; p = np.r_[ax, ztop - .008]; a = ray(p, u); bq = ray(p + .12 * u, -u)
            if a >= 0 and bq >= 0 and .12 - bq - a < .02 and .12 - bq > a: P.append(ax + u[:2] * (a + .12 - bq) / 2); Rm.append((a + .12 - bq) / 2)   # 厚み 2cm 未満だけ(取っ手を外す)
        if len(P) < 6: break
        P = np.array(P); A = np.c_[2 * P, np.ones(len(P))]; sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]; ax = sol[:2]; rho = float(np.sqrt(sol[2] + ax @ ax))
    dl = Rb.T @ np.r_[ax - o[:2], 0]; dc = Rb.T @ np.r_[c - o[:2], 0]
    print(f"init {k} 原点 ({o[0]:+.3f},{o[1]:+.3f},{o[2]:.3f}) 傾き {tilt:4.1f}度 yaw {yaw:+6.1f} 上端 +{(ztop-o[2])*1000:.0f}mm | 軸 − 原点 世界 ({(ax[0]-o[0])*1000:+5.1f},{(ax[1]-o[1])*1000:+5.1f}) 物の座標 ({dl[0]*1000:+5.1f},{dl[1]*1000:+5.1f}) 壁の中径 {rho*1000:.1f}(点 {len(P)}) | 先生の中心 − 原点 世界 ({(c[0]-o[0])*1000:+5.1f},{(c[1]-o[1])*1000:+5.1f}) 物の座標 ({dc[0]*1000:+5.1f},{dc[1]*1000:+5.1f})", flush=True)

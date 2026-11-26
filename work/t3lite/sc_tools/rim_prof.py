#!/usr/bin/env python3
"""縁つまみの物の実物の形: 先生の rim_geo の中心(頂点の平均)と body の原点のずれ・内外の半径、縁の 8mm 下での方位ごとの壁の内面/外面の半径(光線)。
   usage: rim_prof.py <bddl> [物の名前の一部,…]"""
import sys, numpy as np, mujoco as mj
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
env = TX.make_env(Path(_av[1])); env.reset(); keys = _av[2].split(",") if len(_av) > 2 else ["mug", "bowl"]
for _ in range(10): env.step(np.r_[np.zeros(6), -1.0])
M = env.sim.model._model; D = env.sim.data._data
for b in range(M.nbody):
    nm = M.body(b).name or ""
    if not nm.endswith("_main") or not any(k in nm for k in keys): continue
    root = M.body_rootid[b]; gs = [g for g in range(M.ngeom) if M.body_rootid[M.geom_bodyid[g]] == root and M.geom_contype[g] + M.geom_conaffinity[g] > 0]
    V = []
    for g in gs:
        Rg = D.geom_xmat[g].reshape(3, 3); pg = D.geom_xpos[g]
        if M.geom_type[g] == 7: mid = M.geom_dataid[g]; a0, n0 = M.mesh_vertadr[mid], M.mesh_vertnum[mid]; V.append(M.mesh_vert[a0:a0 + n0] @ Rg.T + pg)
        elif M.geom_type[g] == 6: V.append((np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * M.geom_size[g]) @ Rg.T + pg)
    V = np.concatenate(V); c = V[:, :2].mean(0); ztop = float(V[:, 2].max()); top = V[V[:, 2] > ztop - .01]; r = np.linalg.norm(top[:, :2] - c, axis=1)
    o = D.xpos[b]; Rb = D.xmat[b].reshape(3, 3); zax = Rb[:, 2]; tilt = np.degrees(np.arccos(np.clip(zax[2], -1, 1))); yaw = np.degrees(np.arctan2(Rb[1, 0], Rb[0, 0]))
    ct = top[:, :2].mean(0); dloc = Rb.T @ np.r_[c - o[:2], 0]
    print(f"{nm[:28]:28s} geom {len(gs)} 頂点 {len(V)} 傾き {tilt:.1f}度 yaw {yaw:+.0f} | 先生の中心 − 原点 世界 ({(c[0]-o[0])*1000:+.1f},{(c[1]-o[1])*1000:+.1f})mm・物の座標 ({dloc[0]*1000:+.1f},{dloc[1]*1000:+.1f}) | 縁の頂点の平均 − 原点 ({(ct[0]-o[0])*1000:+.1f},{(ct[1]-o[1])*1000:+.1f}) | 上端 原点 +{(ztop-o[2])*1000:.0f}mm r_in {np.percentile(r,5)*1000:.1f} r_out {r.max()*1000:.1f} 中 {(np.percentile(r,5)+r.max())*500:.1f}")
    def ray(p, v):
        bd = -1.0
        for g in gs:
            dd = mj.mj_rayMesh(M, D, g, p, v, None) if M.geom_type[g] == 7 else mj.mju_rayGeom(D.geom_xpos[g], D.geom_xmat[g], M.geom_size[g], p, v, int(M.geom_type[g]), None)
            if dd >= 0 and (bd < 0 or dd < bd): bd = dd
        return bd
    for ref, cc in (("原点", o[:2]), ("先生の中心", c)):
        row = []
        for deg in range(0, 360, 30):
            u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]; ins = []; outs = []
            for h in (.004, .008, .012):
                p = np.r_[cc, ztop - h]; a = ray(p, u); bq = ray(p + .15 * u, -u)
                if a >= 0: ins.append(a)
                if bq >= 0: outs.append(.15 - bq)
            row.append(f"{deg:3d}:{(min(ins)*1000 if ins else -1):4.0f}/{(max(outs)*1000 if outs else -1):4.0f}")
        print(f"   {ref} から 方位:内面/外面(mm) " + " ".join(row))

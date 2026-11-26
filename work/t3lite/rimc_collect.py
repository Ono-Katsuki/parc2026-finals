#!/usr/bin/env python3
"""★ 11/22 縁つまみ(椀・マグ)の「指のあいだの壁の中心」の手本を、方策なしで集める(規則で作るデータ。提出物には入らない)。
   動機: 取っ手つきのマグは body の原点が筒の軸から 13〜19mm 外れている。物の位置の読み(ラベル = 原点)+ 種類ごとの半径で手を置くと、
        マグの向きで手が壁の 10〜30mm 外に来て、内側の指がマグを引きずり、底が支えを 1mm 超押す(done なのに衝突)。配布の赤いマグ 10 init で 5/5 対 0/5(records/2026-10-30/r3x.md)。
   作り方: 学習側の配置(順方向の終わりの状態 + xy・yaw のずらし。配布 bddl は bddl の乱数配置)で、手を壁の近くへ運び、指の閉じる向き(世界の y)へ ±34mm・横へ ±18mm ずらしながら縁の高さまで降ろす。
        物差しの init(配布の init_files の 0〜9・u951・c951・d951 の状態)は読まない。
   ラベル: s = 手の中心から見た壁の中心(閉じる向き = 世界 +y、m)。手の ±45mm から内向きの光線で壁の両面を取り、縁の 9・13・17mm 下(指が閉じる高さのまわり)の中央値。壁が指のあいだに無い / 厚み 2cm 超(取っ手・向かいの壁)は valid = 0。
   保存: 1 回 = 1 npz(w = 手首の jpg、s8 = 状態、e = 手先、o = 物の原点、ax = 筒の軸、lab = [s, 厚み, valid, 横ずれ, 縁の上の高さ]、yaw・rho・ztop・obj)。物が 1.5mm 動いたらそこで切る。
   usage: rimc_collect.py --out D --tasks work/t3_train --eps-mug 16 --eps-bowl 5 --seed 1 --shard k/n   印 RIMC_COLLECT_DONE"""
import argparse, io, os, re, sys, zlib
from pathlib import Path
sys.argv, av = [sys.argv[0]], sys.argv
sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M
sys.argv = av; import numpy as np, mujoco as mj
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--tasks", default="work/t3_train"); ap.add_argument("--eps-mug", type=int, default=16); ap.add_argument("--eps-bowl", type=int, default=5)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--shard", default="0/1"); ap.add_argument("--only", default="")
a = ap.parse_args()
os.environ.setdefault("MUJOCO_GL", "glfw")
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard()
HTS = (.009, .013, .017); FW = .045


def jpg(x):
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(x)).save(b, "JPEG", quality=95); return np.frombuffer(b.getvalue(), np.uint8)


class Geo:   # 物の当たり形状への光線(物の geom だけ)
    def __init__(s, env, bw):
        s.m = env.sim.model._model; s.d = env.sim.data._data; names = [mj.mj_id2name(s.m, mj.mjtObj.mjOBJ_BODY, j) for j in range(s.m.nbody)]
        s.b = mj.mj_name2id(s.m, mj.mjtObj.mjOBJ_BODY, bw + "_main" if (bw + "_main") in names else bw); root = s.m.body_rootid[s.b]
        s.gs = [g for g in range(s.m.ngeom) if s.m.body_rootid[s.m.geom_bodyid[g]] == root and s.m.geom_contype[g] + s.m.geom_conaffinity[g] > 0]
    def ray(s, p, v):
        bd = -1.0
        for g in s.gs:
            dd = mj.mj_rayMesh(s.m, s.d, g, p, v, None) if s.m.geom_type[g] == 7 else mj.mju_rayGeom(s.d.geom_xpos[g], s.d.geom_xmat[g], s.m.geom_size[g], p, v, int(s.m.geom_type[g]), None)
            if dd >= 0 and (bd < 0 or dd < bd): bd = dd
        return bd
    def ztop(s):
        z = -9.0
        for g in s.gs:
            Rg = s.d.geom_xmat[g].reshape(3, 3); pg = s.d.geom_xpos[g]
            if s.m.geom_type[g] == 7: mid = s.m.geom_dataid[g]; a0, n0 = s.m.mesh_vertadr[mid], s.m.mesh_vertnum[mid]; z = max(z, float((s.m.mesh_vert[a0:a0 + n0] @ Rg.T + pg)[:, 2].max()))
            elif s.m.geom_type[g] == 6: z = max(z, float(((np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s.m.geom_size[g]) @ Rg.T + pg)[:, 2].max()))
        return z
    def org(s): return s.d.xpos[s.b].copy()
    def yaw(s): Rb = s.d.xmat[s.b].reshape(3, 3); return float(np.degrees(np.arctan2(Rb[1, 0], Rb[0, 0])))
    def tilt(s): return float(np.degrees(np.arccos(np.clip(s.d.xmat[s.b].reshape(3, 3)[2, 2], -1, 1))))
    def axis(s, zt):   # 縁の 8mm 下の壁の中点に円を当てる(厚み 2cm 未満だけ = 取っ手を外す)
        ax = s.org()[:2].copy(); rho = 0.0; n = 0
        for _ in range(6):
            P = []
            for deg in range(0, 360, 15):
                u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]; p = np.r_[ax, zt - .008]; i = s.ray(p, u); o = s.ray(p + .12 * u, -u)
                if i >= 0 and o >= 0 and .12 - o - i < .02 and .12 - o > i: P.append(ax + u[:2] * (i + .12 - o) / 2)
            n = len(P)
            if n < 6: return None
            P = np.array(P); sol = np.linalg.lstsq(np.c_[2 * P, np.ones(n)], (P ** 2).sum(1), rcond=None)[0]; ax = sol[:2]; rho = float(np.sqrt(max(sol[2] + ax @ ax, 0)))
        return ax, rho
    def label(s, e, zt):   # 手の中心 e(xy)から見た壁の中心(世界 +y 向き)・厚み・valid
        S = []; T = []
        for h in HTS:
            dp = s.ray(np.r_[e[0], e[1] + FW, zt - h], np.r_[0, -1.0, 0]); dm = s.ray(np.r_[e[0], e[1] - FW, zt - h], np.r_[0, 1.0, 0])
            if dp < 0 or dm < 0 or dp + dm > 2 * FW: continue
            th = 2 * FW - dp - dm
            if 0 < th < .02: S.append((dm - dp) / 2); T.append(th)
        return (float(np.median(S)), float(np.median(T)), 1.0) if len(S) >= 2 else (0.0, 0.0, 0.0)


out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tot = 0; nv = 0
bps = [bp for bp in sorted(Path(a.tasks).glob("*.bddl")) if (not a.only or a.only in bp.stem)]
bps = [bp for bp in bps if re.search(r"\(On\s+[a-z_0-9]*(mug|bowl)_\d+\s", bp.read_text().split("(:goal")[-1])]
for bp in M.shard_of(bps, a.shard):
    try: sc = M.Scene(bp, None)
    except BaseException as ex: print("環境失敗", bp.stem[:60], type(ex).__name__, flush=True); continue
    mug = "mug" in sc.obj; os.environ["JYAW"] = "3.14" if mug else "0.35"; n_ep = a.eps_mug if mug else a.eps_bowl; dim = sc.env.robots[0].action_dim
    for ep in range(n_ep):
        ep_id = a.seed * 1000 + ep; fp = out / f"{bp.stem[:120]}_{ep_id}.npz"
        if fp.exists(): continue
        rng = np.random.default_rng([a.seed, ep, zlib.crc32(bp.stem.encode()) % 100000])
        try: sc.reset(ep_id)
        except BaseException as ex: print("リセット失敗", bp.stem[:50], type(ex).__name__, flush=True); continue
        if not sc.obj: break
        g = Geo(sc.env, sc.obj); zt = g.ztop(); fit = g.axis(zt); o0 = g.org()
        if fit is None or g.tilt() > 8: print(f"{bp.stem[:55]} ep{ep_id} 形が取れない(傾き {g.tilt():.0f}度)", flush=True); continue
        ax, rho = fit; e = sc.eef()
        sg = (1.0 if e[1] >= o0[1] else -1.0) * (1.0 if rng.random() < .7 else -1.0)   # 提出の決まり(手のいる側の壁)を 7 割、反対側を 3 割
        dx = rng.uniform(-.018, .018); half = float(np.sqrt(max(rho ** 2 - dx ** 2, 1e-6))); Wp = np.r_[ax[0] + dx, ax[1] + sg * half]   # 壁の中心(手の横位置での)
        dy = rng.uniform(-.034, .034); zh = zt + rng.uniform(.015, .12); zg = zt - rng.uniform(.006, .015); vm = rng.uniform(.35, 1.0)
        Wj, S8, E, O, L = [], [], [], [], []; moved = False

        def rec():
            global moved
            e = sc.eef(); o = g.org()
            if np.abs(o - o0).max() > .0015: moved = True; return
            if np.linalg.norm(e[:2] - ax) > .10 or not (-.02 < e[2] - zt < .16): return
            s_, th, v = g.label(e, zt); Wj.append(jpg(sc.o["robot0_eye_in_hand_image"])); S8.append(M.rawstate(sc.o)); E.append(e.copy()); O.append(o); L.append([s_, th, v, e[0] - ax[0], e[2] - zt])

        def go(p, vmax=1.0):
            e = sc.eef(); v = np.clip((np.asarray(p) - e) * 10, -vmax, vmax); sc.step(np.r_[v, 0, 0, 0, -1.0].astype(np.float32)); rec()

        for _ in range(70):   # 寄る(ホバーの高さへ)
            hp = np.r_[Wp[0], Wp[1] + dy, zh]; go(hp)
            if moved or np.linalg.norm(sc.eef() - hp) < .008: break
        k = 0; nh = int(rng.integers(4, 16))
        while not moved and k < nh:   # ホバーで閉じる向きに滑らせる
            if k % 5 == 0: dy = rng.uniform(-.034, .034)
            go(np.r_[Wp[0], Wp[1] + dy, zh], vmax=.6); k += 1
        zp = sc.eef()[2]; still = 0; k = 0
        while not moved and k < 60:   # 滑らせながら降りる
            if k % 7 == 0 and rng.random() < .5: dy = float(np.clip(dy + rng.normal(0, .012), -.034, .034))
            go(np.r_[Wp[0], Wp[1] + dy, max(zg, sc.eef()[2] - .03)], vmax=vm); z = sc.eef()[2]; still = still + 1 if abs(z - zp) < 3e-4 else 0; zp = z; k += 1
            if z <= zg + .004 or still >= 4: break
        k = 0
        while not moved and still < 4 and k < 6: dy = float(np.clip(dy + rng.normal(0, .006), -.034, .034)); go(np.r_[Wp[0], Wp[1] + dy, zg], vmax=.4); k += 1
        if len(Wj) >= 5:
            L_ = np.array(L, np.float32); np.savez(fp, w=np.array(Wj, dtype=object), s8=np.stack(S8).astype(np.float32), e=np.stack(E).astype(np.float32), o=np.stack(O).astype(np.float32), lab=L_, ax=np.r_[ax, rho, zt].astype(np.float32), yaw=g.yaw(), sg=sg, obj=sc.obj)
            tot += len(Wj); nv += int(L_[:, 2].sum())
        print(f"{bp.stem[:50]} ep{ep_id} {sc.obj[:18]} yaw {g.yaw():+4.0f} 軸−原点 ({(ax[0]-o0[0])*1000:+.0f},{(ax[1]-o0[1])*1000:+.0f})mm 中径 {rho*1000:.0f} 側 {sg:+.0f} コマ {len(Wj)} valid {int(np.array(L)[:, 2].sum()) if L else 0} 動いた {moved} 累計 {tot}/{nv}", flush=True)
    sc.env.close()
print("RIMC_COLLECT_DONE", a.shard, tot, nv, flush=True)

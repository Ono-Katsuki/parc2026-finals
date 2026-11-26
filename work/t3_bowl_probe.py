#!/usr/bin/env python3
"""11/02 T3 の格子の課題(work/t3_grid/*.bddl・init は *.pruned_init)に、椀の縁つまみの作り手(bowl_teacher.py)を当てる試し。
引き出しの中の椀は、人手の掴みを写すと手のひらがキャビネットに当たる・掴めない(直線の先生 0/8・組み合わせの先生 0/4)。
縁の壁だけを本当の状態からつまめば、指先を縁の 1.5cm 下まで入れるだけで済むかを、行動列だけで確かめる(画像は撮らない)。
usage: python t3_bowl_probe.py <本選リポ> <out> --tasks-file f --init-dir work/t3_grid_init [--inits 2]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("fin"); ap.add_argument("out")
ap.add_argument("--tasks-file", required=True)
ap.add_argument("--init-dir", default="work/t3_grid_init")
ap.add_argument("--inits", type=int, default=2)
ap.add_argument("--margin", type=float, default=0.0005)
ap.add_argument("--close-steps", type=int, default=20)
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
sys.path.insert(0, a.fin)
from robosuite.utils import transform_utils as TU  # noqa: E402

W = Path(__file__).resolve().parent
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
stems = [l.strip() for l in open(a.tasks_file) if l.strip()]
k_, n_ = map(int, a.shard.split("/")); stems = stems[k_::n_]
DIRS = [135, 45, 0, 157.5, 112.5, 67.5, 22.5, 180, 90, 202.5, 337.5, 225, 247.5, 270, 292.5, 315]
MAXS = 300


class TI:
    def __init__(self, init):
        self.init_states = init


class Ep:
    """1 回の試行(採点と同じ始め方・変位の見張り・行動の記録)"""

    def __init__(self, env, ti, ooi):
        self.env, self.ti, self.ooi = env, ti, ooi
        env.reset()
        env.sim.set_state_from_flattened(np.asarray(ti.init_states[0])); env.sim.forward()
        z = np.zeros(env.robots[0].action_dim)
        for _ in range(10):
            self.obs, _, _, _ = env.step(z)
        self.base = {k[:-4]: np.asarray(self.obs[k]).copy() for k in self.obs if k.endswith("_pos") and not k.startswith("robot0")
                     and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
        self.dmax = {}; self.acts = []; self.states = []; self.done = False

    def step(self, act):
        self.states.append(np.r_[self.obs["robot0_eef_pos"], self.obs["robot0_eef_quat"], self.obs["robot0_gripper_qpos"]].astype(np.float32))
        self.acts.append(np.asarray(act, np.float32))
        self.obs, _, done, _ = self.env.step(act); self.done = self.done or bool(done)
        for k, p0 in self.base.items():
            d = float(np.abs(np.asarray(self.obs[k + "_pos"]) - p0).sum())
            if d > self.dmax.get(k, 0.0):
                self.dmax[k] = d

    def worst(self):
        return max(self.dmax.values(), default=0.0)

    def eef(self):
        return np.asarray(self.obs["robot0_eef_pos"], np.float64)

    def move(self, p, Rt, grip, n, vmax=0.8, tol=0.004, rtol=0.03):
        p = np.asarray(p, np.float64)
        for _ in range(n):
            if len(self.acts) >= MAXS:
                return False
            err = p - self.eef()
            Rc = TU.quat2mat(np.asarray(self.obs["robot0_eef_quat"], np.float64)); aa = TU.quat2axisangle(TU.mat2quat(Rt @ Rc.T))
            if np.linalg.norm(err) < tol and np.linalg.norm(aa) < rtol:
                return True
            v = err / 0.05 * 1.5; nv = np.linalg.norm(v)
            if nv > vmax:
                v *= vmax / nv
            act = np.zeros(7); act[:3] = v; act[3:6] = np.clip(aa / 0.5, -0.3, 0.3); act[6] = grip
            self.step(act)
        return False

    def hold(self, grip, n):
        for _ in range(n):
            if len(self.acts) >= MAXS:
                return
            act = np.zeros(7); act[6] = grip; self.step(act)


def rim_geometry(env, bw):
    m = env.sim.model
    names = [m.body_id2name(j) for j in range(m.nbody)]
    bid = m.body_name2id(bw + "_main") if (bw + "_main") in names else m.body_name2id(bw)
    root = m.body_rootid[bid]; V = []
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        Rg = env.sim.data.geom_xmat[g].reshape(3, 3); pg = env.sim.data.geom_xpos[g]
        if m.geom_type[g] == 7:
            mid = m.geom_dataid[g]; a0, n0 = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V.append(m.mesh_vert[a0:a0 + n0] @ Rg.T + pg)
        elif m.geom_type[g] == 6:
            cs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
            V.append(cs @ Rg.T + pg)
    V = np.concatenate(V)
    c = V[:, :2].mean(0); ztop = float(V[:, 2].max()); zbot = float(V[:, 2].min())
    r = np.linalg.norm(V[V[:, 2] > ztop - 0.01][:, :2] - c, axis=1)
    return c, ztop, zbot, float(np.percentile(r, 5)), float(r.max())


def finger_axis(env):
    m = env.sim.model; names = [m.body_id2name(j) for j in range(m.nbody)]
    lf = next(n for n in names if n and "leftfinger" in n); rf = next(n for n in names if n and "rightfinger" in n)
    d = env.sim.data.body_xpos[m.body_name2id(rf)] - env.sim.data.body_xpos[m.body_name2id(lf)]
    return d / np.linalg.norm(d)


def target_R(obs, env, u):
    """指先が下・閉じる向きが u(水平)になる手先の回転"""
    R0 = TU.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
    zl = R0.T @ np.array([0, 0, -1.0]); zl /= np.linalg.norm(zl)
    fl = R0.T @ finger_axis(env); fl = fl - zl * (fl @ zl); fl /= np.linalg.norm(fl)
    A = np.stack([fl, zl, np.cross(fl, zl)], 1)
    y_w = np.r_[u, 0.0]; z_w = np.array([0, 0, -1.0])
    return np.stack([y_w, z_w, np.cross(y_w, z_w)], 1) @ A.T


def goal_of(env):
    b = env.env if hasattr(env, "env") else env
    return [tuple(g) for g in b.parsed_problem["goal_state"]]


def place_point(env, obs, f):
    """置き先 f の中心(物なら *_pos、領域なら site)"""
    if f + "_pos" in obs:
        return np.asarray(obs[f + "_pos"], np.float64)
    try:
        return np.asarray(env.sim.data.get_site_xpos(f), np.float64)
    except Exception:
        return None


def surface_z(env, xy, z_top=1.6):
    """xy の真上から光線を下ろし、ロボット・持っている物を除いて最初に当たる衝突用 geom の高さ"""
    import mujoco
    m, d = env.sim.model._model, env.sim.data._data
    z0 = z_top
    for _ in range(12):
        gid = np.array([-1], np.int32)
        dist = mujoco.mj_ray(m, d, np.array([xy[0], xy[1], z0], np.float64), np.array([0, 0, -1.0]),
                             np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, gid)
        if dist < 0:
            return None
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid[0]])) or ""
        if not bn.startswith(("robot0", "gripper0", "mount0")) and not bn.startswith(HELD[0] or "\0"):
            return z0 - float(dist)
        z0 = z0 - float(dist) - 0.002
    return None


def _geoms(env, name):
    """物 name の衝突用 geom ごとの (水平の中心, 水平の半径)(teacher_x.py の _geoms と同じ)"""
    m, d = env.sim.model, env.sim.data
    bids = {b for b in range(m.nbody) if (m.body_id2name(b) or "").startswith(name)}
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in bids and (m.geom_contype[g] or m.geom_conaffinity[g]):
            if m.geom_type[g] == 6:
                Rg = np.asarray(d.geom_xmat[g], np.float64).reshape(3, 3)
                r = float(np.linalg.norm(np.abs(Rg[:2, :]) @ np.asarray(m.geom_size[g], np.float64)))
            else:
                r = float(m.geom_rbound[g])
            out.append((np.array(d.geom_xpos[g][:2], np.float64), r))
    return out


def place_xy(env, obs, x, f, margin=0.02, step=0.01):
    """★ 11/02 置く点の xy(teacher_x.py の _place_xy と同じ考え): f が領域なら箱の中(縁から margin 内側)で隣の物から一番離れた点、
    物なら中心。皿を押す課題で置き場の中心がクリームチーズに近く 0.99〜9mm 動かしていた"""
    b = env.env if hasattr(env, "env") else env
    so = b.object_sites_dict.get(f) if hasattr(b, "object_sites_dict") else None
    if so is None or not hasattr(so, "size"):
        pp = place_point(env, obs, f)
        return None if pp is None else pp[:2]
    keys = [k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in (x, f)]
    nb = [cr for k in keys for cr in _geoms(env, k)]
    gx = _geoms(env, x); cx = np.asarray(obs[x + "_pos"], np.float64)[:2]
    rx = max((float(np.linalg.norm(c - cx)) + r for c, r in gx), default=0.0)
    sp = np.asarray(env.sim.data.get_site_xpos(f), np.float64); sm = np.asarray(env.sim.data.get_site_xmat(f), np.float64)
    half = np.asarray(so.size[:2], np.float64) - margin
    if np.any(half <= 0):
        return sp[:2].copy()
    best = None
    for u in np.arange(-half[0], half[0] + 1e-9, step):
        for v in np.arange(-half[1], half[1] + 1e-9, step):
            q = sp + sm.T @ np.array([u, v, 0.0])
            gap = min((float(np.linalg.norm(q[:2] - c)) - r - rx for c, r in nb), default=1.0)
            key = (min(round(gap, 3), 0.04), -float(np.hypot(u, v)))
            if best is None or key > best[0]:
                best = (key, q[:2].copy())
    return best[1]


HELD = [""]


def attempt(env, ti, ooi, deg, log):
    ep = Ep(env, ti, ooi)
    o = ep.obs
    gs = goal_of(env)
    if len(gs) != 1 or len(gs[0]) != 3 or gs[0][0].lower() not in ("on", "in"):
        return None, f"未対応の目標 {gs}"
    _, bw, f = gs[0]
    if not any(k in bw for k in ("bowl", "plate")) or bw + "_pos" not in o:
        return None, f"未対応の物 {bw}"
    depth = 0.015 if "bowl" in bw else float(os.environ.get("PLATE_DEPTH", "0.008"))   # ★ 11/02 皿も縁をつまむ(縁が低いので浅く)
    HELD[0] = bw
    c, ztop, zbot, r_in, r_out = rim_geometry(env, bw)
    zb_init = float(o[bw + "_pos"][2])
    th = np.deg2rad(deg); u = np.array([np.cos(th), np.sin(th)])
    Rt = target_R(o, env, u)
    pw = c + u * (r_in + r_out) / 2
    zmax = max(float(np.asarray(o[k])[2]) for k in o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k)
    # 1) 縁の上 → 壁の中心まで下ろす
    ep.move([pw[0], pw[1], max(ztop + 0.10, zmax + 0.06)], Rt, -1, 90)
    if not ep.move([pw[0], pw[1], ztop - depth], Rt, -1, 60, vmax=0.4, tol=0.003):
        return None, f"{deg}° 縁まで下ろせない"
    # 2) ゆっくり閉じる → 持ち上げる
    for k in range(a.close_steps):
        act = np.zeros(7); act[6] = -1 + 2 * (k + 1) / a.close_steps; ep.step(act)
    ep.hold(1.0, 6)
    zb0 = float(ep.obs[bw + "_pos"][2])
    ep.move(ep.eef() + [0, 0, 0.10], Rt, 1, 40, vmax=0.4)
    if float(ep.obs[bw + "_pos"][2]) - zb0 < 0.05:
        return None, f"{deg}° 持ち上がらない"
    if ep.worst() >= a.margin:
        return None, f"{deg}° 掴みで {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    # 3) 置き先の上へ(椀の中心を置き先の中心へ)→ 下ろす → ゆっくり開く → 手を引く
    pxy = place_xy(env, ep.obs, bw, f)
    if pxy is None:
        return None, f"置き先 {f} が見つからない"
    pp = np.r_[pxy, 0.0]
    sz = surface_z(env, pp[:2])
    if sz is None:
        return None, f"置き先 {f} の面が無い"
    off = ep.eef() - np.asarray(ep.obs[bw + "_pos"], np.float64)
    bot_off = zb_init - zbot
    hz = max(float(ep.eef()[2]), zmax + 0.12 + (ep.eef()[2] - (float(ep.obs[bw + "_pos"][2]) - bot_off)), sz + 0.15)
    ep.move([ep.eef()[0], ep.eef()[1], hz], Rt, 1, 25, vmax=0.6, tol=0.01)
    ep.move([pp[0] + off[0], pp[1] + off[1], hz], Rt, 1, 70, vmax=0.8, tol=0.008)
    if ep.worst() >= a.margin:
        return None, f"{deg}° 運ぶ途中で {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    gap_ = 0.02 if "bowl" in bw else float(os.environ.get("PLATE_GAP", "0.008"))   # ★ 11/02 皿は低く離す(落ちて滑ると隣に当たる)
    tgt_z = sz + gap_ + bot_off + off[2]
    ep.move([pp[0] + off[0], pp[1] + off[1], tgt_z], Rt, 1, 50, vmax=0.4, tol=0.004)
    for k in range(10):
        act = np.zeros(7); act[6] = 1 - 2 * (k + 1) / 10; ep.step(act)
    ep.move(ep.eef() + [0, 0, 0.08], Rt, -1, 20, vmax=0.3, tol=0.01)
    for _ in range(15):
        if ep.done or len(ep.acts) >= MAXS:
            break
        ep.hold(-1.0, 1)
    if ep.worst() >= a.margin:
        return None, f"{deg}° 置くときに {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    if not ep.done:
        return None, f"{deg}° 目標が立たない({len(ep.acts)} step)"
    if len(ep.acts) > MAXS:
        return None, f"{deg}° 300 step 超え"
    log.append(f"{deg}° {len(ep.acts)} step・最大変位 {ep.worst() * 1000:.2f}mm")
    return ep, ""


rows = {}
from libero.libero.envs import OffScreenRenderEnv
t0 = time.time()
for i, stem in enumerate(stems, 1):
    bddl = W / "t3_grid" / f"{stem}.bddl"
    initf = Path(a.init_dir) / f"{stem}.pruned_init"
    if not initf.exists():
        print(f"[{i}/{len(stems)}] {stem} → init なし", flush=True); continue
    inits = np.asarray(torch.load(initf, weights_only=False))
    txt = bddl.read_text()
    ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", txt, re.S).group(1).split())
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=64, camera_widths=64)
    res = []
    for j in range(min(a.inits, len(inits))):
        ti = TI(inits[j:j + 1]); why = []; log = []; ok = None
        for deg in DIRS:
            try:
                ep, w = attempt(env, ti, ooi, deg, log)
            except Exception as e:
                ep, w = None, f"{deg}° {type(e).__name__}: {str(e)[:60]}"
            if ep is not None:
                ok = ep; break
            why.append(w)
            if w.startswith(("未対応", "置き先")):
                break
        res.append(("成功 " + log[-1]) if ok is not None else ("失敗 " + " / ".join(why[-3:])))
        if ok is not None:
            np.savez_compressed(OUT / f"{stem}__i{j}.npz", action_0=np.stack(ok.acts), state_0=np.stack(ok.states),
                                meta=json.dumps({"task_id": stem, "init": j, "how": log[-1]}, ensure_ascii=False))
    env.close()
    print(f"[{i}/{len(stems)}] {stem} → " + " | ".join(r[:150] for r in res) + f" | {(time.time() - t0) / i:.0f}秒/課題", flush=True)
print("T3_BOWL_PROBE_DONE")

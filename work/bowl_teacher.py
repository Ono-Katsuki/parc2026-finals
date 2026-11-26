#!/usr/bin/env python3
"""11/02 椀を目標の物・領域へ置く手本の作り手(ramekin_teacher.py の一般化。records/2026-10-30/r3x.md)。

T2 の解ける見込みの穴 172 はほぼ全部「物体配置」の変種(物が足された場面)で、人手の再生・移植・直線の先生の旧版(pp_direct)は 0。
ラメキンで効いた「椀の壁の厚みの中心を指の間に置き、閉じる向きを壁に直交させてゆっくり閉じる」掴みで、椀を目標へ運ぶ:
  目標は bddl の goal(1 つの On/In、動かす物が椀)。置き先が物なら物の中心、領域なら site の中心。高さは真下の面を光線で測る。
  init 0 → 0 の行動で 10 step(公式の基準)→ 縁の上 → 壁の中心まで下ろす → 20 step で閉じる → 持ち上げる → 全部の物より高く運ぶ
  → 置き先の上 → 下ろす → ゆっくり開く → 手を引く → 落ち着くのを待つ。つまむ向きを替えながら、対象外の物の L1 変位が MARGIN 未満で目標が立つまで。
画像つきの手本にするのは collect_dpo.py の PARC_REPLAY(ramekin_replay.sh と同じ)。
usage: python bowl_teacher.py <本選リポ> <out> --tasks-file f [--shard i/n]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # LIBERO の init は numpy の pickle

ap = argparse.ArgumentParser()
ap.add_argument("fin"); ap.add_argument("out")
ap.add_argument("--tasks-file", default="")
ap.add_argument("--prefix", default="")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--margin", type=float, default=0.0005)
ap.add_argument("--close-steps", type=int, default=20)
a = ap.parse_args()
sys.path.insert(0, a.fin)
from pipeline.config import EvalConfig  # noqa: E402
from pipeline.environment import EnvironmentManager, TaskInfo  # noqa: E402
from robosuite.utils import transform_utils as TU  # noqa: E402

W = Path(__file__).resolve().parent
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
tc = json.load(open(W / "evalcfg/tc.json"))
want = [l.strip() for l in open(a.tasks_file) if l.strip()] if a.tasks_file else None
jobs = sorted((t["name"], s) for s, L in tc.items() for t in L
              if (t["name"] in want if want else t["name"].startswith(a.prefix)))
k_, n_ = map(int, a.shard.split("/")); jobs = jobs[k_::n_]
em = EnvironmentManager(EvalConfig())
DIRS = [135, 45, 0, 157.5, 112.5, 67.5, 22.5, 180, 90, 202.5, 337.5]   # 試験で良かった順 + 間
MAXS = 300


def task_info(suite, name):
    s = em.get_task_suite(suite)
    if not hasattr(task_info, "idx"):
        task_info.idx = {}
    if suite not in task_info.idx:
        task_info.idx[suite] = {s.get_task(i).name: i for i in range(s.get_num_tasks())}
    i = task_info.idx[suite][name]; t = s.get_task(i)
    # ★ 11/02 init は採点(compe/t2/register.py の _init_states_for)と同じ所から: 物体配置の _add_・_level は libero_newobj のフル名(1 本)
    fn = getattr(t, "init_states_file", "")
    if "_add_" in fn or "_level" in fn:
        from libero.libero import get_libero_path
        init = torch.load(os.path.join(get_libero_path("init_states"), "libero_newobj", t.problem_folder, fn), weights_only=False).reshape(1, -1)
    else:
        init = s.get_task_init_states(i)
    return TaskInfo(task_id=i, name=t.name, language=t.language, bddl_file=s.get_task_bddl_file_path(i),
                    init_states=init, benchmark_name=suite)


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

    def move(self, p, Rt, grip, n, vmax=0.8, tol=0.004, rtol=0.03, stall=False):
        p = np.asarray(p, np.float64); hist = []
        for _ in range(n):
            if len(self.acts) >= MAXS:
                return False
            err = p - self.eef()
            Rc = TU.quat2mat(np.asarray(self.obs["robot0_eef_quat"], np.float64)); aa = TU.quat2axisangle(TU.mat2quat(Rt @ Rc.T))
            if np.linalg.norm(err) < tol and np.linalg.norm(aa) < rtol:
                return True
            # ★ 11/02 stall=True: 5 step で手先が 1mm も動かず向きの誤差も変わらなければ打ち切る(皿は面に着いた後も下ろし続けて 40 step を使い切っていた)
            hist.append((self.eef().copy(), float(np.linalg.norm(aa))))
            if stall and len(hist) > 5 and float(np.linalg.norm(hist[-1][0] - hist[-6][0])) < 0.001 and abs(hist[-1][1] - hist[-6][1]) < 0.01:
                return False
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


def box_geometry(env, bw):
    """衝突形状が箱の物: (中心, 上端 z, 下端 z, 挟む向き(水平・単位), 鉛直の半寸)。水平の短い辺が 3.5cm(半寸)を超えれば None"""
    m = env.sim.model; d = env.sim.data
    names = [m.body_id2name(j) for j in range(m.nbody)]
    bid = m.body_name2id(bw + "_main") if (bw + "_main") in names else m.body_name2id(bw)
    root = m.body_rootid[bid]
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root or m.geom_type[g] != 6 or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        Rg = d.geom_xmat[g].reshape(3, 3); cen = d.geom_xpos[g].copy(); h = m.geom_size[g]
        iu = int(np.argmax(np.abs(Rg[2])))                     # 鉛直に近い軸
        hz = [i for i in range(3) if i != iu]
        ic = min(hz, key=lambda i: h[i])                       # 水平の短い辺を挟む
        if h[ic] > 0.035:
            return None
        t = Rg[:, ic].copy(); t[2] = 0.0; t /= max(1e-6, float(np.linalg.norm(t)))
        hup = float(h[iu] * abs(Rg[2, iu]) + sum(h[i] * abs(Rg[2, i]) for i in hz))   # 鉛直方向の半分の高さ
        return cen, float(cen[2] + hup), float(cen[2] - hup), t[:2], hup
    return None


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
    if bw + "_pos" not in o:
        return None, f"未対応の物 {bw}"
    HELD[0] = bw
    zb_init = float(o[bw + "_pos"][2])
    if any(k in bw for k in ("bowl", "plate")):
        depth = 0.015 if "bowl" in bw else float(os.environ.get("PLATE_DEPTH", "0.008"))   # ★ 11/02 皿も縁をつまむ(縁が低いので浅く)
        c, ztop, zbot, r_in, r_out = rim_geometry(env, bw)
        th = np.deg2rad(deg); u = np.array([np.cos(th), np.sin(th)])
        Rt = target_R(o, env, u)
        pw = c + u * (r_in + r_out) / 2
    else:
        # ★ 11/02 箱(衝突形状が箱 1 つ: プリン・クリームチーズなど)は上の面の中央を、水平の 2 辺のうち短い向き(幅 7cm 以下)に挟む。向きは 0°/180° だけ
        bx = box_geometry(env, bw)
        if bx is None:
            return None, f"未対応の物 {bw}(箱でない・幅が 7cm 超)"
        if deg not in (0, 180):
            return None, f"{deg}° 箱は 0°/180° だけ"
        cen, ztop, zbot, u0, hup = bx; u = u0 if deg == 0 else -u0
        Rt = target_R(o, env, u); pw = cen[:2].copy(); depth = max(0.006, min(0.015, 2 * hup - 0.006))
    zmax = max(float(np.asarray(o[k])[2]) for k in o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k)
    # 1) 縁の上 → 壁の中心まで下ろす
    ph = []
    # ★ 11/02 上空・持ち上げ・運びは向きの許容を緩める(1.7° を待って上限まで使い切り、皿は 300 step を超えていた。向きは縁へ下ろす段で詰める)
    ep.move([pw[0], pw[1], max(ztop + 0.10, zmax + 0.06)], Rt, -1, 90, tol=0.008, rtol=0.1); ph.append(('上空', len(ep.acts)))
    ok_rim = ep.move([pw[0], pw[1], ztop - depth], Rt, -1, 60, vmax=0.4, tol=0.003)
    # ★ 11/02 皿は指先が縁の斜面に乗って 4〜5mm 手前で止まる(当たるのは皿自身)。縁の下 6mm 以内・横 5mm 以内で他の物が動いていなければ閉じてみる
    #   (持ち上がるか・変位・置けたかは後の判定がそのまま見る。teacher_x --rim と同じ扱い)
    if not ok_rim and ep.eef()[2] <= ztop - depth + 0.006 and np.linalg.norm(ep.eef()[:2] - pw) <= 0.005 and ep.worst() < a.margin:
        ok_rim = True
    if not ok_rim:
        m_ = env.sim.model; d_ = env.sim.data; cp = set()
        for i_ in range(d_.ncon):
            c_ = d_.contact[i_]; b1 = m_.body_id2name(m_.geom_bodyid[c_.geom1]) or ""; b2 = m_.body_id2name(m_.geom_bodyid[c_.geom2]) or ""
            if ("robot0" in b1 or "gripper0" in b1) != ("robot0" in b2 or "gripper0" in b2):
                cp.add((b1 if "gripper0" not in b1 and "robot0" not in b1 else b2)[:22])
        e_ = np.array([pw[0], pw[1], ztop - depth]) - ep.eef()
        return None, f"{deg}° 縁まで下ろせない(残り {np.round(e_ * 100, 1).tolist()}cm・接触 {sorted(cp)[:3]}・手先から台座 {np.linalg.norm(ep.eef()[:2] - np.array([-0.66, 0.0])):.2f}m)"
    # 2) ゆっくり閉じる → 持ち上げる
    for k in range(a.close_steps):
        act = np.zeros(7); act[6] = -1 + 2 * (k + 1) / a.close_steps; ep.step(act)
    ph.append(('縁', len(ep.acts) - a.close_steps)); ep.hold(1.0, 6); ph.append(('閉じ', len(ep.acts)))
    zb0 = float(ep.obs[bw + "_pos"][2])
    ep.move(ep.eef() + [0, 0, 0.10], Rt, 1, 40, vmax=0.4, tol=0.01, rtol=0.3); ph.append(('持ち上げ', len(ep.acts)))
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
    ep.move([ep.eef()[0], ep.eef()[1], hz], Rt, 1, 25, vmax=0.6, tol=0.01, rtol=0.3)
    ph.append(('上げ', len(ep.acts) if ep.move([ep.eef()[0], ep.eef()[1], ep.eef()[2]], Rt, 1, 0) or True else 0))
    ep.move([pp[0] + off[0], pp[1] + off[1], hz], Rt, 1, 70, vmax=0.8, tol=0.015, rtol=0.3, stall=True); ph.append(('運び', len(ep.acts), np.round(np.array([pp[0] + off[0], pp[1] + off[1], hz]) - ep.eef(), 3).tolist()))   # 持った物の重みで 8mm に入りきらず上限を使い切っていた
    if ep.worst() >= a.margin:
        return None, f"{deg}° 運ぶ途中で {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    gap_ = 0.02 if "bowl" in bw else float(os.environ.get("PLATE_GAP", "0.008"))   # ★ 11/02 皿は低く離す(落ちて滑ると隣に当たる)
    tgt_z = sz + gap_ + bot_off + off[2]
    ep.move([pp[0] + off[0], pp[1] + off[1], tgt_z], Rt, 1, 40, vmax=0.4, tol=0.008, rtol=0.3, stall=True); ph.append(('下ろし', len(ep.acts), np.round(np.array([pp[0] + off[0], pp[1] + off[1], tgt_z]) - ep.eef(), 3).tolist()))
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
        return None, f"{deg}° 目標が立たない({len(ep.acts)} step・段 {ph})"
    if len(ep.acts) > MAXS:
        return None, f"{deg}° 300 step 超え"
    log.append(f"{deg}° {len(ep.acts)} step・最大変位 {ep.worst() * 1000:.2f}mm・段 {ph}")
    return ep, ""


rows = {}
rp = OUT / f"replay_{k_}.json"
if rp.exists():
    rows = json.loads(rp.read_text())
t0 = time.time()
for i, (name, suite) in enumerate(jobs, 1):
    if name in rows:
        continue
    ti = task_info(suite, name)
    ooi = em.get_obj_of_interest(ti)
    env = em.create_env(ti)
    why = []; log = []; ok = None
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
    env.close()
    if ok is not None:
        f = OUT / f"{name[:150]}.npz"
        np.savez_compressed(f, action_0=np.stack(ok.acts), state_0=np.stack(ok.states),
                            meta=json.dumps({"task_id": name, "suite": suite, "how": log[-1], "tried": why}, ensure_ascii=False))
        rows[name] = [str(f.resolve()), 0]
        rp.write_text(json.dumps(rows, ensure_ascii=False, indent=0))
    print(f"[{i}/{len(jobs)}] {name[:80]} → {'成功 ' + log[-1] if ok is not None else '失敗 ' + ' / '.join([w for w in why if '箱は' not in w][-3:])} | {(time.time() - t0) / i:.0f}秒/課題", flush=True)
(OUT / f"tasks_{k_}.txt").write_text("".join(n + "\n" for n in rows))
print(f"BOWL_TEACHER_DONE {len(rows)}/{len(jobs)}")

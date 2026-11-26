#!/usr/bin/env python3
"""11/02 ラメキンの上の椀を皿へ置く手本の作り手(records/2026-10-30/r3x.md「ラメキンは解ける」)。

ramekin_rim_probe.py で、椀の壁の厚みの中心を指の間に置き・閉じる向きを壁に直交させてゆっくり閉じれば、
ラメキンは 0.11〜0.19mm しか動かず椀が持ち上がると分かった。ここでは課題ごとに本当の状態から:
  init 0 → 0 の行動で 10 step(公式の基準)→ 縁の上へ → 壁の中心まで下ろす → 20 step かけて閉じる → 持ち上げる
  → 皿の中心の上へ運ぶ → 下ろす → ゆっくり開く → 手を引く → 落ち着くのを待つ
を、つまむ向きを替えながら(良い順に)試し、対象外の物の L1 変位が MARGIN(既定 0.5mm)未満のまま目標が立ったものの行動列を保存する。
画像つきの手本にするのは collect_dpo.py の PARC_REPLAY(採点と同じ条件で再生し、本当に成功したものだけ保存)。
出力: <out>/<課題>.npz(action_0・state_0・meta)・<out>/replay.json({課題: [npz, 0]})・<out>/tasks.txt
usage: python ramekin_teacher.py <本選リポ> <out> [--tasks-file f | --prefix pick_up_the_black_bowl_on_the_ramekin] [--shard i/n]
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
ap.add_argument("--prefix", default="pick_up_the_black_bowl_on_the_ramekin")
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


def attempt(env, ti, ooi, deg, log):
    ep = Ep(env, ti, ooi)
    o = ep.obs
    bowls = [k[:-4] for k in o if "bowl" in k and k.endswith("_pos") and "_to_" not in k]
    ram = next((k[:-4] for k in o if "ramekin" in k and k.endswith("_pos") and "_to_" not in k), None)
    plate = next((k[:-4] for k in o if "plate" in k and k.endswith("_pos") and "_to_" not in k), None)
    if ram is None or plate is None:
        return None, "ラメキンか皿が無い"
    bw = min((b for b in bowls if b in ooi) or bowls, key=lambda b: np.linalg.norm(o[b + "_pos"][:2] - o[ram + "_pos"][:2]))
    c, ztop, zbot, r_in, r_out = rim_geometry(env, bw)
    zb_init = float(o[bw + "_pos"][2])
    th = np.deg2rad(deg); u = np.array([np.cos(th), np.sin(th)])
    Rt = target_R(o, env, u)
    pw = c + u * (r_in + r_out) / 2
    # 1) 縁の上 → 壁の中心まで下ろす
    ep.move([pw[0], pw[1], ztop + 0.10], Rt, -1, 90)
    if not ep.move([pw[0], pw[1], ztop - 0.015], Rt, -1, 60, vmax=0.4, tol=0.003):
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
    # 3) 皿の中心の上へ(椀の中心を皿の中心へ)→ 下ろす → ゆっくり開く → 手を引く
    off = ep.eef() - np.asarray(ep.obs[bw + "_pos"], np.float64)
    pp = np.asarray(ep.obs[plate + "_pos"], np.float64)
    bot_off = zb_init - zbot                                       # 椀の基準点(*_pos)から底まで(置いた時と同じ時点で測る)
    hz = max(float(ep.eef()[2]), pp[2] + 0.18)
    ep.move([ep.eef()[0], ep.eef()[1], hz], Rt, 1, 20, vmax=0.6, tol=0.01)
    ep.move([pp[0] + off[0], pp[1] + off[1], hz], Rt, 1, 60, vmax=0.8, tol=0.008)
    tgt_z = pp[2] + 0.025 + bot_off + off[2]
    ep.move([pp[0] + off[0], pp[1] + off[1], tgt_z], Rt, 1, 40, vmax=0.4, tol=0.004)
    for k in range(10):
        act = np.zeros(7); act[6] = 1 - 2 * (k + 1) / 10; ep.step(act)
    ep.move(ep.eef() + [0, 0, 0.08], Rt, -1, 20, vmax=0.3, tol=0.01)
    for _ in range(15):
        if ep.done or len(ep.acts) >= MAXS:
            break
        ep.hold(-1.0, 1)
    if ep.worst() >= a.margin:
        return None, f"{deg}° 運ぶ・置くで {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    if not ep.done:
        return None, f"{deg}° 目標が立たない({len(ep.acts)} step)"
    if len(ep.acts) > MAXS:
        return None, f"{deg}° 300 step 超え"
    log.append(f"{deg}° {len(ep.acts)} step・最大変位 {ep.worst() * 1000:.2f}mm")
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
    env.close()
    if ok is not None:
        f = OUT / f"{name[:150]}.npz"
        np.savez_compressed(f, action_0=np.stack(ok.acts), state_0=np.stack(ok.states),
                            meta=json.dumps({"task_id": name, "suite": suite, "how": log[-1], "tried": why}, ensure_ascii=False))
        rows[name] = [str(f.resolve()), 0]
        rp.write_text(json.dumps(rows, ensure_ascii=False, indent=0))
    print(f"[{i}/{len(jobs)}] {name[:80]} → {'成功 ' + log[-1] if ok is not None else '失敗 ' + ' / '.join(why[-3:])} | {(time.time() - t0) / i:.0f}秒/課題", flush=True)
(OUT / f"tasks_{k_}.txt").write_text("".join(n + "\n" for n in rows))
print(f"RAMEKIN_TEACHER_DONE {len(rows)}/{len(jobs)}")

#!/usr/bin/env python3
"""11/02 皿を押して目標の領域へ動かす手本の作り手(T2 の穴「push the plate to the front of the stove」の物体配置の変種 31、bowl_teacher.py と同じ骨組み)。

静止テスト(公式の手順)で動かず・腕の届く範囲にある T2 の穴 52 のうち 31 がこの型。人手の再生・移植は足された物に当たって 0。
本当の状態から: init 0 → 0 の行動で 10 step(公式の基準)→ 指を閉じて、皿の「目標と反対側」の縁の外・机から 1.5cm の高さへ
(上から降りる)→ 目標の向きへまっすぐ押す(皿の中心が領域の中心に着くまで、ゆっくり)→ 上へ抜く → 落ち着くのを待つ。
押す向きの横ずれ(手の幅)を替えながら、対象外の物の L1 変位が MARGIN 未満で目標が立つまで試す。
画像つきの手本にするのは collect_dpo.py の PARC_REPLAY(box の r3_transplant.sh)。
usage: python push_teacher.py <本選リポ> <out> --tasks-file f [--shard i/n]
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
DIRS = [0.0, 0.02, -0.02, 0.04, -0.04]   # 押す線の横ずれ(m)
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


HELD = [""]


def attempt(env, ti, ooi, deg, log):
    """deg = 押す線の横ずれ(m)"""
    ep = Ep(env, ti, ooi)
    o = ep.obs
    gs = goal_of(env)
    if len(gs) != 1 or len(gs[0]) != 3 or gs[0][0].lower() != "on" or "plate" not in gs[0][1]:
        return None, f"未対応の目標 {gs}"
    _, pl, f = gs[0]
    p = np.asarray(o[pl + "_pos"], np.float64)
    t = place_point(env, o, f)
    if t is None:
        return None, f"置き先 {f} が見つからない"
    d = t[:2] - p[:2]; L = float(np.linalg.norm(d))
    if L < 0.01:
        return None, "もう目標の上"
    d /= L; nrm = np.array([-d[1], d[0]])
    tz = surface_z(env, p[:2] - d * 0.12)                         # 押し始めの点の下の面(机)
    if tz is None:
        return None, "机の面が無い"
    # 皿の半径 = 皿の衝突形状の水平の広がり
    c, ztop, zbot, r_in, r_out = rim_geometry(env, pl)
    r = r_out
    Rt = target_R(o, env, nrm)                                     # 指の並びを押す向きと直交(手の幅で押す)
    start = np.r_[p[:2] - d * (r + 0.035) + nrm * deg, tz + float(os.environ.get('PUSH_Z', '0.03'))]
    zmax = max(float(np.asarray(o[k])[2]) for k in o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k)
    ep.hold(1.0, 4)                                                # 指を閉じる
    ep.move([start[0], start[1], max(zmax + 0.08, start[2] + 0.12)], Rt, 1, 90, vmax=0.8, tol=0.01)
    if not ep.move(start, Rt, 1, 60, vmax=0.4, tol=0.006):
        e = ep.eef()
        return None, (f"横ずれ {deg * 100:+.0f}cm 押し始めの点へ降りられない(狙い {start[0]:.3f},{start[1]:.3f},{start[2]:.3f}・"
                      f"手先 {e[0]:.3f},{e[1]:.3f},{e[2]:.3f}・机 {tz:.3f}・皿 {p[0]:.3f},{p[1]:.3f} 半径 {r * 100:.1f}cm・目標 {t[0]:.3f},{t[1]:.3f})")
    if ep.worst() >= a.margin:
        return None, f"横ずれ {deg * 100:+.0f}cm 降りるときに {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    # 皿の中心が目標の中心に着くまで押す(手先は皿の後ろの縁を押す = 皿の中心 + (r + 余裕))
    for _ in range(120):
        if len(ep.acts) >= MAXS or ep.done:
            break
        pc = np.asarray(ep.obs[pl + "_pos"], np.float64)[:2]
        rem = float((t[:2] - pc) @ d)
        if rem <= 0.005:
            break
        goal_e = np.r_[ep.eef()[:2] + d * min(rem, 0.02), start[2]]
        err = goal_e - ep.eef(); v = err / 0.05 * 1.5; nv = np.linalg.norm(v)
        if nv > 0.35:
            v *= 0.35 / nv
        Rc = TU.quat2mat(np.asarray(ep.obs["robot0_eef_quat"], np.float64)); aa = TU.quat2axisangle(TU.mat2quat(Rt @ Rc.T))
        act = np.zeros(7); act[:3] = v; act[3:6] = np.clip(aa / 0.5, -0.3, 0.3); act[6] = 1.0
        ep.step(act)
    ep.move(ep.eef() - np.r_[d * 0.03, 0.0], Rt, 1, 10, vmax=0.3, tol=0.01)   # 少し引いてから上へ
    ep.move(ep.eef() + [0, 0, 0.08], Rt, 1, 15, vmax=0.4, tol=0.01)
    for _ in range(15):
        if ep.done or len(ep.acts) >= MAXS:
            break
        ep.hold(1.0, 1)
    if ep.worst() >= a.margin:
        return None, f"横ずれ {deg * 100:+.0f}cm 押すときに {max(ep.dmax, key=ep.dmax.get)} が {ep.worst() * 1000:.2f}mm"
    if not ep.done:
        pc = np.asarray(ep.obs[pl + "_pos"], np.float64)[:2]
        return None, f"横ずれ {deg * 100:+.0f}cm 目標が立たない(残り {float(np.linalg.norm(t[:2] - pc)) * 100:.1f}cm・{len(ep.acts)} step)"
    if len(ep.acts) > MAXS:
        return None, f"横ずれ {deg * 100:+.0f}cm 300 step 超え"
    log.append(f"横ずれ {deg * 100:+.0f}cm {len(ep.acts)} step・最大変位 {ep.worst() * 1000:.2f}mm")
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
    print(f"[{i}/{len(jobs)}] {name[:80]} → {'成功 ' + log[-1] if ok is not None else '失敗 ' + ' / '.join(why[-3:])} | {(time.time() - t0) / i:.0f}秒/課題", flush=True)
(OUT / f"tasks_{k_}.txt").write_text("".join(n + "\n" for n in rows))
print(f"PUSH_TEACHER_DONE {len(rows)}/{len(jobs)}")

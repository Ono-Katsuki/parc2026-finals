#!/usr/bin/env python3
"""11/02 ラメキンの上の椀を「縁の壁だけつまむ」なら、ラメキンを 1mm 以上動かさずに持ち上げられるか(records/2026-10-30/r3x.md)。

9/12 の人手再生(0/30)は、閉じる瞬間に指の片方が先に縁へ当たって椀を横へ押し、下のラメキンを引きずっていた(3.5〜9.6mm)。
ここでは本当の状態から、壁の厚みの中心がちょうど指の間に来る位置・指の閉じる向きを壁に直交させて、ゆっくり閉じる。
手順は公式の採点と同じ: init 0 → 0 の行動で 10 step(基準)→ obj_of_interest 以外の L1 変位を毎 step 見る。
usage: python ramekin_rim_probe.py <本選リポ> [課題名] [--dirs 8] [--close-steps 20]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})

FIN = Path(sys.argv[1])
sys.path.insert(0, str(FIN))
from pipeline.config import EvalConfig  # noqa: E402
from pipeline.environment import EnvironmentManager, TaskInfo  # noqa: E402
from robosuite.utils import transform_utils as TU  # noqa: E402

args = [a for j, a in enumerate(sys.argv[2:], 2) if not a.startswith("--") and not sys.argv[j - 1].startswith("--")]
TASK = args[0] if args else "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate_table_1"
NDIR = int(sys.argv[sys.argv.index("--dirs") + 1]) if "--dirs" in sys.argv else 8
NCLOSE = int(sys.argv[sys.argv.index("--close-steps") + 1]) if "--close-steps" in sys.argv else 20
DEPTH = float(os.environ.get("RIM_DEPTH", "0.015"))

em = EnvironmentManager(EvalConfig())
suite = em.get_task_suite("libero_spatial")
idx = {suite.get_task(i).name: i for i in range(suite.get_num_tasks())}
i = idx[TASK]; task = suite.get_task(i)
ti = TaskInfo(task_id=i, name=task.name, language=task.language, bddl_file=suite.get_task_bddl_file_path(i),
              init_states=suite.get_task_init_states(i), benchmark_name="libero_spatial")
ooi = em.get_obj_of_interest(ti)
env = em.create_env(ti)


def start():
    env.reset()
    env.sim.set_state_from_flattened(np.asarray(ti.init_states[0]))
    env.sim.forward()
    z = np.zeros(env.robots[0].action_dim)
    for _ in range(10):
        o, _, _, _ = env.step(z)
    base = {k[:-4]: np.asarray(o[k]).copy() for k in o if k.endswith("_pos") and not k.startswith("robot0")
            and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
    return o, base


obs, base = start()
print("課題", TASK, "| 対象", sorted(ooi), "| 見張る", sorted(base))
# ラメキンの上の椀 = 椀のうちラメキンに一番近い(水平)もの
bowls = [k[:-4] for k in obs if k.startswith("akita_black_bowl") and k.endswith("_pos") and "_to_" not in k]
ram = next(k[:-4] for k in obs if "ramekin" in k and k.endswith("_pos") and "_to_" not in k)
bw = min(bowls, key=lambda b: np.linalg.norm(obs[b + "_pos"][:2] - obs[ram + "_pos"][:2]))
print("椀", bw, np.round(obs[bw + "_pos"], 3), "ラメキン", ram, np.round(obs[ram + "_pos"], 3))

# 椀の衝突用メッシュの頂点(世界座標)から縁の高さ・壁の内外の半径を測る
m = env.sim.model   # ★ reset で MjSim が作り直されるので毎回 env.sim を引く
bid = m.body_name2id(bw + "_main") if (bw + "_main") in [m.body_id2name(j) for j in range(m.nbody)] else m.body_name2id(bw)
root = m.body_rootid[bid]
V = []
for g in range(m.ngeom):
    if m.body_rootid[m.geom_bodyid[g]] != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
        continue                                                   # 見た目だけの geom(衝突しない)は除く
    Rg = env.sim.data.geom_xmat[g].reshape(3, 3); pg = env.sim.data.geom_xpos[g]
    if m.geom_type[g] == 7:                                        # メッシュ: 頂点
        mid = m.geom_dataid[g]; a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V.append(m.mesh_vert[a:a + n] @ Rg.T + pg)
    elif m.geom_type[g] == 6:                                      # 箱(椀は小さな箱 41 個でできている): 8 隅
        hs = m.geom_size[g]
        cs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hs
        V.append(cs @ Rg.T + pg)
if not V:   # 診断: 椀の geom の一覧
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] == root:
            print("  geom", g, m.geom_id2name(g), "type", m.geom_type[g], "contype", m.geom_contype[g], "conaff", m.geom_conaffinity[g], "group", m.geom_group[g])
    raise SystemExit("椀のメッシュが見つからない")
V = np.concatenate(V)
c = V[:, :2].mean(0); ztop = V[:, 2].max()
band = V[V[:, 2] > ztop - 0.01]
r = np.linalg.norm(band[:, :2] - c, axis=1)
r_out, r_in = float(r.max()), float(np.percentile(r, 5))
print(f"縁の高さ {ztop:.3f}・壁の外 {r_out * 100:.2f}cm・内 {r_in * 100:.2f}cm(頂点 {len(V)})")


def eef():
    return np.asarray(obs["robot0_eef_pos"], np.float64)


def finger_axis():
    """指の閉じる向き(世界座標、左指 → 右指)"""
    mm = env.sim.model
    names = [mm.body_id2name(j) for j in range(mm.nbody)]
    lf = next(n for n in names if n and "leftfinger" in n); rf = next(n for n in names if n and "rightfinger" in n)
    d = env.sim.data.body_xpos[mm.body_name2id(rf)] - env.sim.data.body_xpos[mm.body_name2id(lf)]
    return d / np.linalg.norm(d)


def run(u, close_steps):
    """方向 u(水平の単位ベクトル)の縁をつまむ。戻り値: 各段の最大変位(mm)・持ち上がったか"""
    global obs
    obs, base = start()
    dmax = {}

    def watch(o):
        for k, p0 in base.items():
            d = float(np.abs(np.asarray(o[k + "_pos"]) - p0).sum())
            dmax[k] = max(dmax.get(k, 0.0), d)

    # 目標の向き: 指先が下・閉じる向き = u(壁に直交)
    R0 = TU.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
    fa = finger_axis(); fa_l = R0.T @ fa                         # 指の向きを手先の座標で
    z_w = np.array([0, 0, -1.0]); y_w = np.r_[u, 0.0]                  # u は水平の単位ベクトル(2 次元)
    # 手先の座標で「指の向き fa_l」が世界の u になり、手先の z(指先の向き)が下になる回転
    zl = R0.T @ np.array([0, 0, -1.0]); zl /= np.linalg.norm(zl)                 # 手先の座標で「いま下を向いている軸」= 指先の向き
    fa_l = fa_l - zl * (fa_l @ zl); fa_l /= np.linalg.norm(fa_l)
    A = np.stack([fa_l, zl, np.cross(fa_l, zl)], 1); B = np.stack([y_w, z_w, np.cross(y_w, z_w)], 1)
    Rt = B @ A.T                                                   # 手先の座標 → 世界: 指の向き → u・指先 → 下
    pw = np.r_[c + u * (r_in + r_out) / 2, 0.0]

    def move(p, grip, n, vmax=0.8, tol=0.004):
        global obs
        for _ in range(n):
            err = p - eef()
            Rc = TU.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64)); aa = TU.quat2axisangle(TU.mat2quat(Rt @ Rc.T))
            if np.linalg.norm(err) < tol and np.linalg.norm(aa) < 0.03:
                return True
            v = err / 0.05 * 1.5; nv = np.linalg.norm(v)
            if nv > vmax:
                v *= vmax / nv
            a = np.zeros(7); a[:3] = v; a[3:6] = np.clip(aa / 0.5, -0.3, 0.3); a[6] = grip
            obs, _, _, _ = env.step(a); watch(obs)
        return False

    log = {}
    move(np.r_[pw[:2], ztop + 0.10], -1, 120); log["上"] = dict(dmax)
    ok = move(np.r_[pw[:2], ztop - DEPTH], -1, 80, vmax=0.4, tol=0.003); log["下ろす"] = dict(dmax)
    off = np.linalg.norm(eef()[:2] - pw[:2]) * 1000
    for k in range(close_steps):                                   # ゆっくり閉じる(-1 → +1)
        a = np.zeros(7); a[6] = -1 + 2 * (k + 1) / close_steps
        obs, _, _, _ = env.step(a); watch(obs)
    for _ in range(8):
        a = np.zeros(7); a[6] = 1.0
        obs, _, _, _ = env.step(a); watch(obs)
    log["閉じる"] = dict(dmax)
    z0 = float(obs[bw + "_pos"][2])
    move(np.r_[eef()[:2], eef()[2] + 0.10], 1, 60, vmax=0.3); log["持ち上げ"] = dict(dmax)
    lifted = float(obs[bw + "_pos"][2]) - z0
    return ok, off, log, lifted, float(np.abs(obs.get("robot0_gripper_qpos", [0, 0])).sum())


res = []
for k in range(NDIR):
    th = 2 * np.pi * k / NDIR
    u = np.array([np.cos(th), np.sin(th)])
    ok, off, log, lifted, gq = run(u, NCLOSE)
    worst = {ph: max(d.items(), key=lambda x: x[1]) if d else ("", 0) for ph, d in log.items()}
    line = " / ".join(f"{ph} {w[0][:18]} {w[1] * 1000:.2f}mm" for ph, w in worst.items())
    print(f"向き {np.rad2deg(th):5.0f}°: 下ろせた {ok}・壁の中心からのずれ {off:.1f}mm・持ち上がり {lifted * 100:.1f}cm・指 {gq * 100:.2f}cm | {line}", flush=True)
    res.append({"deg": float(np.rad2deg(th)), "reached": ok, "off_mm": off, "lift_cm": lifted * 100,
                "worst_mm": {ph: w[1] * 1000 for ph, w in worst.items()}})
best = min(res, key=lambda r: max(r["worst_mm"].values()) if r["lift_cm"] > 4 else 1e9)
print("RIM_PROBE_DONE 最良", json.dumps(best, ensure_ascii=False))

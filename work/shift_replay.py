#!/usr/bin/env python3
"""物体位置のずれの場面を人手デモから作る(2026-09-30、ユーザーの指示)。

LIBERO-plus の Objects Layout 移動型(_level{L}_sample{S})は全物体の置き場を level L で最大 3L cm ずらす
(09/30 実測: 中央 0.84L cm、90% 2.5L cm)。配布設定の object_pos_noise も同じ種類。人手デモは物体が動くと
そのままでは通らないので、次の手順で 1 本を作る:
  1. 人手デモ k の init で、動かせる物体(自由関節)を同じ分布でずらし、落ち着くまで静止させる
     (落ちる・倒れる・重なって弾ける配置は捨てる)。
  2. 元の init でデモを再生して手先の軌道・グリッパ指令・物体の位置を記録し、掴む物(掴んでから離すまでに一番動いた物体)と
     置き場(離したときに掴んだ物に一番近い物体。固定具なら動かない)を決める。
  3. 軌道を曲げる: 掴むまでは対象物のずれへ、運ぶ間に置き場のずれへ、最小躍度で移す(始点は動かさない)。
  4. デモの行動 + 曲げの差分 + 小さい誤差補正で追う。掴む・離す瞬間は手先が 8mm 以内に寄るまで待つ(最大 10 step)。
  5. 採用 = 成功 ∧ 非対象物の変位 ≤ 1mm(基準は静止後、公式と同じ)∧ 300 step 以内。
task_id は <基タスク>_level{L}_sample{100+k}(LIBERO-plus の sample は 1〜3 なので物差しの id と重ならない。make_mix の
STRIP で基タスクに戻る)、category は Objects Layout。
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from reverse_harvest import snap  # noqa: E402
from replay_fast import bddl_language, npz_name, done_ids  # noqa: E402
from ris_approach import POS_SCALE, ROT_SCALE, ROT_CAP, eef_pose  # noqa: E402


def free_objects(env):
    """動かせる物体の自由関節名(ロボット・固定具を除く)。"""
    out = []
    for jn in env.sim.model.joint_names:
        if jn.startswith("robot") or jn.startswith("gripper"):
            continue
        jid = env.sim.model.joint_name2id(jn)
        if env.sim.model.jnt_type[jid] == 0:   # mjJNT_FREE
            out.append(jn)
    return out


def obj_pos(env, jn):
    return np.asarray(env.sim.data.get_joint_qpos(jn)[:3], np.float64).copy()


def record_demo(env, init, acts, settle):
    """元の init でデモを開ループ再生し、手先・グリッパ指令・物体位置を記録。成功しなければ None。"""
    env.reset(); env.sim.set_state_from_flattened(init); env.sim.forward()
    dim = env.robots[0].action_dim
    for _ in range(settle):
        env.step(np.zeros(dim))
    objs = free_objects(env)
    P, Rm, O = [], [], []
    done = False
    for t in range(len(acts)):
        p, r = eef_pose(env); P.append(p); Rm.append(r); O.append({j: obj_pos(env, j) for j in objs})
        _, _, done, _ = env.step(acts[t])
        if done:
            break
    p, r = eef_pose(env); P.append(p); Rm.append(r); O.append({j: obj_pos(env, j) for j in objs})
    if not done:
        return None
    return {"P": np.array(P), "R": np.array(Rm), "O": O, "g": np.asarray(acts[:len(P) - 1, 6]), "T": len(P) - 1, "objs": objs}


def find_roles(rec):
    """掴む時刻・離す時刻・掴む物・置き場。掴まないタスク(押す・回す)は None。"""
    g = rec["g"]
    t_grasp = next((t for t in range(1, len(g)) if g[t] > 0 >= g[t - 1]), None)
    if t_grasp is None:
        return None
    t_rel = next((t for t in range(t_grasp + 1, len(g)) if g[t] <= 0 < g[t - 1]), rec["T"])
    O = rec["O"]
    mv = {j: np.linalg.norm(O[min(t_rel, rec["T"])][j] - O[t_grasp][j]) for j in rec["objs"]}
    tgt = max(mv, key=mv.get)
    if mv[tgt] < 0.03:   # 掴んでも動かない(引き出しの取っ手など)
        return None
    p_end = O[min(t_rel, rec["T"])][tgt]
    cand = {j: np.linalg.norm((O[min(t_rel, rec["T"])][j] - p_end)[:2]) for j in rec["objs"] if j != tgt}
    dst = min(cand, key=cand.get) if cand and min(cand.values()) < 0.12 else None
    return {"t_grasp": t_grasp, "t_rel": t_rel, "tgt": tgt, "dst": dst}


def make_shift(env, init, level, rng, settle):
    """init の動かせる物体を level L(最大 3L cm、半径 3L·u²)でずらして静止。壊れた配置は None。
    戻り値: (静止後の sim 状態, {関節名: 実際の xy ずれ})"""
    env.reset(); env.sim.set_state_from_flattened(init); env.sim.forward()
    objs = free_objects(env)
    before = {j: obj_pos(env, j) for j in objs}
    for j in objs:
        ad = env.sim.model.get_joint_qpos_addr(j)
        a0 = ad[0] if isinstance(ad, tuple) else ad
        r = 0.03 * level * rng.random() ** 2; th = rng.uniform(0, 2 * np.pi)
        env.sim.data.qpos[a0] += r * np.cos(th); env.sim.data.qpos[a0 + 1] += r * np.sin(th)
    env.sim.forward()
    dim = env.robots[0].action_dim
    target = {j: obj_pos(env, j) for j in objs}
    for _ in range(max(settle, 40)):
        env.step(np.zeros(dim))
    after = {j: obj_pos(env, j) for j in objs}
    for j in objs:
        if abs(after[j][2] - before[j][2]) > 0.01:          # 落ちた・載った・弾けた
            return None, None
        if np.linalg.norm((after[j] - target[j])[:2]) > 0.01:   # 静止中に 1cm 以上動いた = 重なって押し合った
            return None, None
    return env.sim.get_state().flatten().copy(), {j: (after[j] - before[j])[:2] for j in objs}


def _mj(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def warp_offsets(rec, roles, off):
    """各 step の手先の曲げ量 w(t)(xy、z は 0)。掴むまでは対象物のずれへ、運ぶ間に置き場のずれへ。"""
    T = rec["T"]; tg, tr = roles["t_grasp"], roles["t_rel"]
    d_t = np.r_[off[roles["tgt"]], 0.0]
    d_d = np.r_[off[roles["dst"]], 0.0] if roles["dst"] else np.zeros(3)
    w = np.zeros((T + 1, 3))
    a1 = max(tg - 5, 1)
    b0, b1 = min(tg + 5, tr), max(tr - 5, min(tg + 5, tr))
    for t in range(T + 1):
        if t <= a1:
            w[t] = d_t * _mj(t / a1)
        elif t <= b0:
            w[t] = d_t
        elif t <= b1:
            w[t] = d_t + (d_d - d_t) * _mj((t - b0) / max(b1 - b0, 1))
        else:
            w[t] = d_d
    return w


def track(env, obs, rec, roles, w, acts, record, after, k_fb=0.6, k_r=0.5, grip_tol=0.008, hold_max=10, max_steps=300):
    """曲げた軌道を追う。行動 = デモの行動 + 曲げの差分/0.05 + k_fb·(参照 − 現在)/0.05、回転の補正は小さく。"""
    from robosuite.utils import transform_utils as T
    dim = env.robots[0].action_dim
    t = 0; n = 0; stalls = 0; done = False; hold = 0
    Tn = rec["T"]
    while t < Tn and n < max_steps:
        p, Rc = eef_pose(env)
        ref = rec["P"][t] + w[t]
        a = np.asarray(acts[t], np.float32).copy()
        a[:3] += (w[min(t + 1, Tn)] - w[t]) / POS_SCALE + k_fb * (ref - p) / POS_SCALE
        corr = T.quat2axisangle(T.mat2quat(rec["R"][t] @ Rc.T)) / ROT_SCALE * k_r
        a[3:6] += np.clip(corr, -ROT_CAP, ROT_CAP)
        a[:6] = np.clip(a[:6], -1.0, 1.0)
        # 掴む・離す瞬間は参照点に寄るまで待つ(グリッパは直前の状態のまま、進めない)
        switching = t in (roles["t_grasp"], roles["t_rel"])
        if switching and np.linalg.norm(ref - p) > grip_tol and hold < hold_max:
            a[:3] = np.clip(k_fb * 1.5 * (ref - p) / POS_SCALE, -1.0, 1.0); a[3:6] = np.clip(corr, -ROT_CAP, ROT_CAP)
            a[6] = acts[t - 1][6] if t > 0 else acts[t][6]
            hold += 1; stalls += 1
        else:
            hold = 0; t += 1
        record(obs, a)
        obs, _, done, _ = env.step(a)
        after(obs)
        n += 1
        if done:
            break
    # デモの終わりで成功していなければ、最後の姿勢のまま少し待つ(置いた物が落ち着いて判定が通る場合)
    k = 0
    while not done and k < 15 and n < max_steps:
        a = np.zeros(dim, np.float32); a[6] = acts[-1][6]
        record(obs, a); obs, _, done, _ = env.step(a); after(obs); n += 1; k += 1
    return obs, done, stalls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="人手デモ(action_i / initstate_i)。例 work/pool_human_l90")
    ap.add_argument("--suite", required=True, help="bddl の suite(libero_90x / libero_spatial …)。pool の meta の suite を優先")
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="1,2,3,4,5")
    ap.add_argument("--per-base", type=int, default=10, help="基タスクあたりの試行(デモ × level)")
    ap.add_argument("--skip-base", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--lp", default=str(Path.home() / "dev/LIBERO-plus"))
    ap.add_argument("--workdir", default="/tmp/shift_wd")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    rng = random.Random(a.seed)
    levels = [int(x) for x in a.levels.split(",")]
    files = sorted(Path(a.pool).glob("*.npz"))
    if a.only:
        keys = [k for k in a.only.split("|") if k]; files = [f for f in files if any(k in f.name for k in keys)]
    metas = {f: json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in files}
    if a.skip_base:
        skip = {l.strip() for l in open(a.skip_base) if l.strip()}
        files = [f for f in files if metas[f]["task_id"] not in skip]
    if a.limit:
        files = files[: a.limit]
    # 環境は評価と同じ作り(pipeline の EnvironmentManager)。基タスクを T1_TASKS.csv に登録する
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    lpl = Path(a.lp) / "libero/libero/bddl_files"
    rows = []
    for i, f in enumerate(files):
        base = metas[f]["task_id"]; suite = metas[f].get("suite") or a.suite
        p = lpl / suite / f"{base}.bddl"
        rows.append({"task_num": i, "task_id": base, "instruction": bddl_language(p) if p.exists() else metas[f].get("instruction", ""),
                     "libero_plus_id": i, "suite": suite, "category": "Objects Layout", "difficulty_level": ""})
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done_set = {t for t, _ in done_ids(out)}   # ★ 09/30 既にある task_id(中身で判定)。done は env の終了フラグと別名
    t0 = time.time(); tot = {"try": 0, "ok": 0, "col": 0, "bad_layout": 0, "no_roles": 0}
    for fi, f in enumerate(files):
        base = metas[f]["task_id"]; info = infos.get(base)
        if info is None:
            print(f"[{fi+1}] 未登録 {base[:60]}", flush=True); continue
        d = np.load(f, allow_pickle=True); m = metas[f]
        n_demo = len(m["episodes"])
        try:
            interest = set(parse_obj_of_interest(info.bddl_file)); env = em.create_env(info)
        except Exception as ex:
            print(f"[{fi+1}] 環境失敗 {base[:50]} {ex}", flush=True); continue
        eps = {}; n_try = 0
        for k in range(a.per_base):
            i = (fi * 7 + k) % n_demo; level = levels[k % len(levels)]
            if f"action_{i}" not in d.files:
                continue
            acts = np.asarray(d[f"action_{i}"], np.float32); init = np.asarray(d[f"initstate_{i}"])
            try:
                rec = record_demo(env, init, acts, a.settle)
                roles = find_roles(rec) if rec else None
                if roles is None:
                    tot["no_roles"] += 1; continue
                st, off = make_shift(env, init, level, rng, a.settle)
                if st is None:
                    tot["bad_layout"] += 1; continue
                n_try += 1
                env.reset(); env.sim.set_state_from_flattened(st); env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(a.settle):
                    obs, _, _, _ = env.step(np.zeros(dim))
                others0 = {kk[:-4]: np.asarray(obs[kk]).copy() for kk in obs if kk.endswith("_pos") and not kk.startswith("robot0")
                           and not kk.endswith("_to_robot0_eef_pos") and kk[:-4] not in interest}
                dmax = {}; fr, wr_, sts, acs = [], [], [], []
                def rec_(o, act):
                    f_, w_, s_ = snap(o); fr.append(f_); wr_.append(w_); sts.append(s_); acs.append(np.asarray(act, np.float32).copy())
                def mon(o):
                    for kk, v in others0.items():
                        c = o.get(kk + "_pos")
                        if c is not None:
                            dmax[kk] = max(dmax.get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
                w = warp_offsets(rec, roles, off)
                obs, done, stalls = track(env, obs, rec, roles, w, acts, rec_, mon)
                col = any(v > 0.001 for v in dmax.values())
                tot["col"] += int(col)
                if not done or col or len(acs) > 300:
                    continue
                # ★ 品質(試走: 大きくずらすと掴む前の待ちで jerk が人手の 2 倍・飽和 2〜3%)。元のデモより荒いものは採らない
                A = np.asarray(acs, np.float64)
                jk = float(np.sqrt((np.diff(A[:, :6], n=3, axis=0) ** 2).mean())) / 0.05 ** 3
                jk0 = float(np.sqrt((np.diff(acts[:, :6].astype(np.float64), n=3, axis=0) ** 2).mean())) / 0.05 ** 3
                sat = float(np.mean(np.abs(A[:, :6]) >= 0.999))
                if jk > 1.5 * jk0 or sat > 0.01:
                    tot["quality"] = tot.get("quality", 0) + 1; continue
                shift_cm = {j[:-7] if j.endswith("_joint0") else j: round(float(np.linalg.norm(v)) * 100, 2) for j, v in off.items()}
                eps[len(eps)] = (fr, wr_, sts, acs, {"ep": len(eps), "src_ep": i, "seed": int(m["episodes"][i].get("seed", i)),
                                 "success": True, "collided": False, "steps": len(acs), "speed": 1.0, "mode": "shift_warp",
                                 "level": level, "stalls": stalls, "target": roles["tgt"], "dest": roles["dst"],
                                 "shift_cm": shift_cm, "src": m["episodes"][i].get("src", f"demo_{i}")})
            except Exception as ex:
                print(f"    失敗 {type(ex).__name__}: {str(ex)[:80]}", flush=True)
        env.close()
        tot["try"] += n_try; tot["ok"] += len(eps)
        # level ごとに 1 ファイル(task_id が level を持つ)
        by_level = {}
        for v in eps.values():
            by_level.setdefault(v[4]["level"], []).append(v)
        for level, vs in by_level.items():
            tid = f"{base}_level{level}_sample{100 + fi % 900}"
            payload = {"meta": json.dumps({"task_id": tid, "category": "Objects Layout", "suite": m.get("suite") or a.suite,
                                           "instruction": rows[fi]["instruction"], "base_task": base, "speed": 1.0,
                                           "src_pool": a.pool, "harvest": "shift_replay_v1", "mode": "shift_warp",
                                           "episodes": [dict(v[4], ep=j) for j, v in enumerate(vs)]})}
            for j, (fr, wr_, sts, acs, _) in enumerate(vs):
                payload[f"front_{j}"] = np.asarray(fr, dtype=object); payload[f"wrist_{j}"] = np.asarray(wr_, dtype=object)
                payload[f"state_{j}"] = np.asarray(sts, np.float32); payload[f"action_{j}"] = np.asarray(acs, np.float32)
            if tid in done_set:   # ★ 09/30 既にある(前回の走行)level は保存しない
                continue
            np.savez_compressed(out / npz_name(tid, "__shift.npz"), **payload)   # ★ 09/30 以前は tid[:110] で長い基タスク名の level が上書きされていた
        print(f"[{fi+1}/{len(files)}] {base[:50]} ok {len(eps)}/{n_try} | 累計 採用 {tot['ok']}/{tot['try']} 衝突 {tot['col']} "
              f"配置不可 {tot['bad_layout']} 掴まない {tot['no_roles']} 品質 {tot.get('quality', 0)} {(time.time()-t0)/60:.0f}分", flush=True)
    print(f"=== SHIFT_REPLAY_DONE 採用 {tot['ok']}/{tot['try']} → {out} ===", flush=True)


if __name__ == "__main__":
    main()

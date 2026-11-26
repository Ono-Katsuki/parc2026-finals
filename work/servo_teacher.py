#!/usr/bin/env python
"""教師(OFT / π / f5rep)の成功軌跡を **腕の最高速で追従し直して** 短い蒸留データを作る(2026-09-12)。

背景: 人手デモは平均 0.95cm/step で腕の最高速(飽和行動で 1.25〜1.36cm/step)の 75%、圧縮の余地は 1〜2 割。
      教師の自己ロールアウトは 0.68cm/step・休止(<2mm) 2 割で余裕が倍ある(pool_oft 実測)。
方法: 同じ場面(task_id + init_states[(seed-seed0) % n])を作り直し、記録済みの EE 軌道(state_i[:, :3] 位置 / [3:7] 姿勢)を
      弧長 lookahead の閉ループで追う。目標点 = 現在位置に最も近い通過点から弧長 L 先(角を切らない)。休止は自動的に飛ぶ。
      グリッパの切替点では位置を grip_tol まで寄せてから切り替え、dwell step 留まる(閉じ切る時間)。
採用: done ∧ 非対象物の変位 ≤ 1mm ∧ 元より短い。出力スキーマは pool と同じ(front/wrist/state/action + meta.episodes)。
除外: kick / preroll / ris>0 のエピソード(場面を再現できない)、物差し task_id、開始 EE が記録と 5mm 以上ずれる本(再現失敗)。
使い方:
  ./venv/bin/python work/servo_teacher.py --pool work/pool_oft --out work/pool_servo_oft --limit 5
"""
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from reverse_harvest import snap  # noqa: E402


def follow(env, obs, pos, quat, grip, others0, sink, L=0.02, gain=5.0, grip_tol=0.008, dwell=8, extra=25, L_near=0.01, near_r=0.05, gain_near=2.5):
    """★切替点(掴む/放す)の手前 near_r(弧長)と直後 10 step は lookahead を L_near に落とし、目標まで 1.5cm 以内は gain_near に落とす。
    高ゲインのままだと目標付近で振動して grip_tol まで寄れず(実測 closed=0 で 244 step 空転)、角を切ると置き損なう(ketchup 0/4)。"""
    from robosuite.utils import transform_utils as T
    front, wrist, states, acs = sink
    N = len(pos)
    S = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    trans = [k for k in range(1, N) if (grip[k] > 0) != (grip[k - 1] > 0)]
    dim = env.robots[0].action_dim
    k_near = 0; g_cmd = float(grip[0]); ti = 0; dwell_left = 0; done = False; dmax = {}; n_sat = 0
    end_left = extra
    for _ in range(int(N * 1.3) + extra + dwell * (len(trans) + 1)):
        cur = np.asarray(obs["robot0_eef_pos"], np.float32)
        # 最近傍の通過点(単調に進める)
        w_end = min(k_near + 20, N)
        dd = np.linalg.norm(pos[k_near:w_end] - cur, axis=1)
        k_near = k_near + int(np.argmin(dd))
        # 弧長 L 先を目標に。次のグリッパ切替点は越えない
        gnext = trans[ti] if ti < len(trans) else None
        near_tr = (gnext is not None and S[gnext] - S[k_near] < near_r) or (ti > 0 and k_near - trans[ti - 1] < 10)
        L_eff = L_near if near_tr else L
        k_t = k_near
        while k_t + 1 < N and S[k_t + 1] - S[k_near] <= L_eff:
            k_t += 1
        if gnext is not None and k_t >= gnext:
            k_t = gnext
        tgt = pos[k_t]; err = tgt - cur; dist = float(np.linalg.norm(err))
        if dwell_left > 0:
            dwell_left -= 1
        elif gnext is not None and k_t == gnext and dist < grip_tol:
            g_cmd = float(grip[gnext]); dwell_left = dwell; ti += 1
        Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"])); Rt = T.quat2mat(quat[k_t])
        aa = T.quat2axisangle(T.mat2quat(Rt @ Rc.T))
        a = np.zeros(dim, np.float32)
        g = gain if dist > 0.015 else gain_near
        a[:3] = np.clip(err / 0.05 * g, -1.0, 1.0); a[3:6] = np.clip(aa / 0.5, -1.0, 1.0); a[6] = g_cmd
        n_sat += int(np.sum(np.abs(a[:3]) > 0.99))
        f_, w_, s_ = snap(obs)
        front.append(f_); wrist.append(w_); states.append(s_); acs.append(a.copy())
        obs, _, done, _ = env.step(a)
        for kk, v in others0.items():
            c = obs.get(kk + "_pos")
            if c is not None:
                dmax[kk] = max(dmax.get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
        if done:
            break
        if k_near >= N - 1 and ti >= len(trans) and dwell_left == 0:
            end_left -= 1
            if end_left <= 0:
                break
    return done, dmax, n_sat / max(3 * len(acs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--exclude-csv", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="/tmp/servo_teacher_wd")
    ap.add_argument("--lookahead", type=float, default=0.03, help="弧長先読み(m)。0.02: 6/8 比0.8、0.03: 6/8 比0.6〜0.75、0.04: 5/8")
    ap.add_argument("--gain", type=float, default=5.0)
    ap.add_argument("--dwell", type=int, default=10)
    ap.add_argument("--grip-tol", type=float, default=0.008)
    ap.add_argument("--per-task", type=int, default=0, help="タスクごとの成功エピソード上限(0=全部)")
    ap.add_argument("--limit", type=int, default=0, help="タスク数の上限(試走用)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    tc = json.load(open(a.tc)); suite_of = {t["name"]: s for s, L in tc.items() for t in L}
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    for f in a.exclude_csv:
        with open(f) as fh:
            for row in csv.DictReader(fh):
                excl.add(row.get("task_id", ""))

    files = []
    for p in a.pool:
        files += sorted(Path(p).glob("*.npz"))
    if a.shuffle:
        random.Random(a.seed).shuffle(files)
    metas = {}
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        if m["task_id"] in excl or m["task_id"] not in suite_of:
            continue
        metas[f] = m
        if a.limit and len(metas) >= a.limit:
            break
    print(f"対象 {len(metas)} ファイル(物差し/未知タスク除外後)", flush=True)

    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    rows = []; seen = set()
    for f, m in metas.items():
        if m["task_id"] in seen:
            continue
        seen.add(m["task_id"])
        rows.append({"task_num": len(rows), "task_id": m["task_id"], "instruction": m["instruction"],
                     "libero_plus_id": len(rows), "suite": suite_of[m["task_id"]], "category": m["category"], "difficulty_level": ""})
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tot = dict(try_=0, ok=0, col=0, mismatch=0, skip=0); ratios = []; t0 = time.time()
    for fi, (f, m) in enumerate(metas.items(), 1):
        tid = m["task_id"]; out_name = f"{tid[:110]}__servo.npz"
        if (out / out_name).exists() or (out / (out_name + ".none")).exists():   # .none = 前回 0 本(再試行しない)
            continue
        info = infos.get(tid)
        if info is None:
            print(f"[{fi}] 未登録 {tid[:60]}", flush=True); continue
        d = np.load(f, allow_pickle=True)
        seed0 = int(m.get("seed0", 42))
        cand = [(i, e) for i, e in enumerate(m["episodes"])
                if e.get("success") and not e.get("collided") and not e.get("kick_steps") and not e.get("preroll", 0)
                and not e.get("ris", 0) and f"state_{i}" in d.files and f"action_{i}" in d.files]
        if not cand:
            tot["skip"] += 1; continue
        if a.per_task:
            cand = cand[: a.per_task]
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            n_init = max(int(e.get("seed", seed0)) - seed0 for _, e in cand) + 1
            init = em.get_perturbed_init_states(info, PerturbationConfig(), max(n_init, 1))
        except Exception as e:
            print(f"[{fi}] 環境失敗 {tid[:50]} {type(e).__name__}: {str(e)[:80]}", flush=True); continue
        eps = {}; n_try = n_ok = n_col = n_mis = 0
        for i, e in cand:
            n_try += 1
            try:
                st = np.asarray(d[f"state_{i}"], np.float32); ac = np.asarray(d[f"action_{i}"], np.float32)
                idx = int(e.get("seed", seed0)) - seed0
                env.reset(); env.sim.set_state_from_flattened(init[idx % len(init)]); env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                if np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - st[0, :3]) > 0.005:
                    n_mis += 1; continue
                others0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                           if k.endswith("_pos") and not k.startswith("robot0")
                           and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                front, wrist, states, acs = [], [], [], []
                done, dmax, sat = follow(env, obs, st[:, :3], st[:, 3:7], ac[:, 6], others0, (front, wrist, states, acs),
                                         L=a.lookahead, gain=a.gain, grip_tol=a.grip_tol, dwell=a.dwell)
                col = any(v > 0.001 for v in dmax.values()); n_col += int(col)
                if not done or col or len(acs) >= len(ac):
                    continue
                ratios.append(len(acs) / len(ac))
                eps[len(eps)] = (front, wrist, states, acs,
                                 {"ep": len(eps), "src_ep": i, "seed": int(e.get("seed", seed0)), "success": True, "collided": False,
                                  "steps": len(acs), "orig_steps": int(len(ac)), "ratio": round(len(acs) / len(ac), 3), "sat": round(sat, 3)})
                n_ok += 1
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:60]}", flush=True)
        if eps:
            payload = {"meta": json.dumps({
                "task_id": tid, "category": m["category"], "instruction": m["instruction"], "suite": suite_of[tid],
                "src_pool": str(f.parent), "src_file": f.name, "harvest": "servo_teacher_v1",
                "lookahead": a.lookahead, "gain": a.gain, "dwell": a.dwell, "episodes": [v[4] for v in eps.values()]})}
            for k, (fr, wr, s_, ac_, _) in eps.items():
                payload[f"front_{k}"] = np.asarray(fr, dtype=object); payload[f"wrist_{k}"] = np.asarray(wr, dtype=object)
                payload[f"state_{k}"] = np.asarray(s_, np.float32); payload[f"action_{k}"] = np.asarray(ac_, np.float32)
            np.savez_compressed(out / out_name, **payload)
        elif n_try:
            (out / (out_name + ".none")).write_text(f"tried {n_try} ok 0 col {n_col} mismatch {n_mis}\n")
        tot["try_"] += n_try; tot["ok"] += n_ok; tot["col"] += n_col; tot["mismatch"] += n_mis
        r = f"{np.mean(ratios):.2f}" if ratios else "-"
        print(f"[{fi}/{len(metas)}] {m['category'][:8]} {tid[:44]} ok {n_ok}/{n_try} 衝突 {n_col} 不一致 {n_mis} "
              f"累計 {tot['ok']}/{tot['try_']} 長さ比 {r} {(time.time()-t0)/60:.0f}分", flush=True)
        env.close()
    print(f"=== SERVO_TEACHER_DONE 採用 {tot['ok']}/{tot['try_']}(衝突 {tot['col']} 不一致 {tot['mismatch']} 空 {tot['skip']}) "
          f"長さ比 中央 {np.median(ratios) if ratios else float('nan'):.2f} → {out} ===", flush=True)


if __name__ == "__main__":
    main()

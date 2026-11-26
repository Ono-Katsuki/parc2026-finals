#!/usr/bin/env python
"""★ 10/05 「先生が K step 動かしてから R1 に戻す」と R1 が続けて成功するか(Codex のセカンドオピニオン、ユーザーの指示)。

DPO の組は「R1 の失敗した状態 t0 で、先生の最初の 8 step ≻ R1 の 8 step」。先生の成功は最後まで先生が動かした結果なので、
最初の 8 step だけ先生に寄っても、その後 R1 が続けられなければ DPO の 1 チャンクの選好は効かない。それを学習前に測る。
  K=0  : t0 で R1 に戻す(t0 で推論し直すだけ。元の走行はチャンクの途中だった組が多い)
  K=8  : 先生 8 step → R1
  K=16 : 先生 16 step → R1
再生は teacher_v0 と同じ手順(reset → init → 静止 10 step → R1 の記録を t0 まで、手先 1mm 以内・t0 までに接触なし)。
成功 = 課題達成 かつ 非対象物の変位 ≤ 1mm(collect_dpo と同じ、変位の基準は静止 10 step の後)。

  # R1 のサーバ(oft/venv/bin/python work/f5rep27000_srv/policy_server.py --port 8017)を先に起こす
  ./venv/bin/python work/teacher/handback_check.py --n 40 --ks 0,8,16 --out work/teacher/handback_1005.json
"""
from __future__ import annotations
import argparse, csv, json, os, random, shutil, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:] = [q for q in sys.path if "PARC2026_final" not in q]
sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(R))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(R / "work/dpo_pairs/teacher_pairs.json"))
    ap.add_argument("--root", default=str(R / "work"), help="プールの親(pool_mac_t12 / pool_teacher_dpo など)")
    ap.add_argument("--n", type=int, default=40, help="元エピソードの数(1 本につき組を 1 つ)")
    ap.add_argument("--ks", default="0,8,16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--workdir", default="/tmp/handback_wd")
    ap.add_argument("--out", default=str(R / "work/teacher/handback_1005.json"))
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    root = Path(a.root)

    # ---- 組を選ぶ: 元エピソード(プール・ファイル・ep)ごとに 1 組、乱数で固定
    pairs = json.loads(Path(a.pairs).read_text())
    by_src = defaultdict(list)
    for p in pairs:
        by_src[tuple(p["l"][:3])].append(p)
    rng = random.Random(a.seed)
    srcs = sorted(by_src); rng.shuffle(srcs)
    picks = [rng.choice(sorted(by_src[s], key=lambda q: q["l"][3])) for s in srcs[: a.n]]
    print(f"組 {len(pairs)}・元エピソード {len(by_src)} → {len(picks)} 組 × K={ks}", flush=True)

    # ---- 環境(teacher_v0 と同じ手順)
    metas = {}
    for p in picks:
        z = np.load(root / p["l"][0] / p["l"][1], allow_pickle=True)
        metas[(p["l"][0], p["l"][1])] = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
    tc = json.load(open(a.tc)); suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    tids = sorted({m["task_id"] for m in metas.values() if m["task_id"] in suite_of})
    ins = {m["task_id"]: m.get("instruction", "") for m in metas.values()}
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    rows = [{"task_num": i, "task_id": t, "instruction": ins[t], "libero_plus_id": i, "suite": suite_of[t][0],
             "category": suite_of[t][1], "difficulty_level": ""} for i, t in enumerate(tids)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    from pipeline.remote_policy import RemotePolicyClient
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    remote = RemotePolicyClient(server_url=f"http://127.0.0.1:{a.port}", timeout_sec=180)
    remote.wait_for_server(timeout=120)
    KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")

    out = Path(a.out); res = json.loads(out.read_text()) if out.exists() else []
    done_keys = {(r["src"], r["t0"], r["k"]) for r in res}
    t_start = time.time(); n_run = 0
    for j, p in enumerate(picks, 1):
        pool, fname, ep, t0 = p["l"]
        m = metas[(pool, fname)]; tid = m["task_id"]; info = infos.get(tid)
        src = f"{pool}/{fname}:{ep}"
        if info is None:
            print(f"[{j}] 飛ばす(info なし) {tid[:50]}", flush=True); continue
        z = np.load(root / pool / fname, allow_pickle=True)
        acts = np.asarray(z[f"action_{ep}"], np.float32); st = np.asarray(z[f"state_{ep}"], np.float32)
        wa = np.asarray(np.load(root / p["w"][0] / p["w"][1], allow_pickle=True)["action_0"], np.float32)
        if not np.allclose(wa[:t0], acts[:t0]):
            print(f"[{j}] ★ 先生の先頭が R1 の記録と一致しない → 飛ばす {src}", flush=True); continue
        N = len(m["episodes"]); seed0 = int(m.get("seed0", 42)); off0 = int(m.get("init_off") or 0)
        interest = set(parse_obj_of_interest(info.bddl_file))
        instr = m.get("instruction") or info.language
        for K in ks:
            if (src, t0, K) in done_keys:
                continue
            if t0 + K > len(wa):
                continue
            env = em.create_env(info)
            init = em.get_perturbed_init_states(info, PerturbationConfig(), N + off0)[off0:]
            seed = seed0 + ep
            random.seed(seed); np.random.seed(seed % (2 ** 32))
            env.reset(); env.sim.set_state_from_flattened(init[ep % len(init)]); env.sim.forward()
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            p0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                  if k.endswith("_pos") and not k.startswith("robot0")
                  and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
            disp = {k: 0.0 for k in p0}

            def step_(act):
                o, _, d, _ = env.step(act)
                for k_, v0 in p0.items():
                    c = o.get(k_ + "_pos")
                    if c is not None:
                        disp[k_] = max(disp[k_], float(np.sum(np.abs(np.asarray(c) - v0))))
                return o, d
            err = 0.0; done = False
            for t in range(t0):
                err = max(err, float(np.abs(np.asarray(obs["robot0_eef_pos"]) - st[t][:3]).max()))
                obs, done = step_(acts[t])
            col_pre = any(v > 0.001 for v in disp.values())
            if err > 0.001 or col_pre or done:
                print(f"[{j}] K={K} 飛ばす: 再生の誤差 {err*1000:.2f}mm / t0 までに接触 {col_pre} / 達成済み {done}", flush=True)
                env.close(); break
            for t in range(t0, t0 + K):
                obs, done = step_(wa[t])
                if done or any(v > 0.001 for v in disp.values()):
                    break
            col_teacher = any(v > 0.001 for v in disp.values())
            n_r1 = 0
            if not done and not col_teacher:
                remote.reset(instruction=instr, seed=seed)   # サーバのチャンクを捨てて、この場面から推論し直す
                for t in range(t0 + K, a.max_steps):
                    act = np.asarray(remote.get_action({k_: np.asarray(obs[k_]) for k_ in KEYS}), np.float32).reshape(-1)[:7]
                    obs, done = step_(act); n_r1 += 1
                    if done or any(v > 0.001 for v in disp.values()):   # 衝突したら成功は無いので打ち切る
                        break
            collided = any(v > 0.001 for v in disp.values())
            ok = bool(done) and not collided
            top = sorted(disp.items(), key=lambda x: -x[1])[:2]
            r = {"src": src, "task": tid, "cat": m.get("category"), "t0": t0, "k": K, "success": ok, "done": bool(done),
                 "collided": collided, "col_in_teacher": col_teacher, "steps": t0 + K + n_r1, "r1_steps": n_r1,
                 "disp_top2": [[k_, round(v, 4)] for k_, v in top], "orig": p.get("r1")}
            res.append(r); n_run += 1
            out.write_text(json.dumps(res, ensure_ascii=False, indent=0))
            el = time.time() - t_start
            print(f"[{j}/{len(picks)}] K={K:2d} {'成功' if ok else ('衝突' if collided else '未達')} "
                  f"steps {r['steps']} (R1 {n_r1}) 元={p.get('r1')} | {tid[:44]} | {el/max(n_run,1):.0f}秒/本", flush=True)
            env.close()
    # ---- まとめ
    print("\n=== K ごとの成功(同じ組の集合で)", flush=True)
    ok_src = defaultdict(dict)
    for r in res:
        ok_src[(r["src"], r["t0"])][r["k"]] = r
    full = [v for v in ok_src.values() if all(K in v for K in ks)]
    for K in ks:
        s = sum(v[K]["success"] for v in full); c = sum(v[K]["collided"] for v in full)
        ct = sum(v[K]["col_in_teacher"] for v in full)
        u = sum((not v[K]["success"]) and (not v[K]["collided"]) for v in full)
        print(f"  K={K:2d}: 成功 {s}/{len(full)}  衝突 {c}(うち先生の区間で {ct})  未達 {u}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

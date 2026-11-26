#!/usr/bin/env python
"""人手デモ(libero_90 hdf5 → pool_human)を**評価と同じシミュレータ・同じ記録器**で再生し、
画像付きの順方向教師データ(rev プールと同じスキーマ)にする。

★ hdf5 の画像(128×128・上下反転規約)をそのまま使わない理由: 配線ミスが本番の差だった
  (memory: parc2026-wiring-was-the-gap)。reverse_harvest と同じ snap() で記録すれば、
  反転プールと画像規約・解像度・state 規約が完全に一致する。
★ 人手デモは自分の init_state からしか再現しない(開ループ)。done にならない本は捨てる。
★ 成功 = done かつ 非対象物の変位≤1mm(公式の衝突定義。memory: collision-is-inside-success)。
"""
import argparse, csv, io, json, os, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from reverse_harvest import snap  # noqa: E402  同じ記録器


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_human"))
    ap.add_argument("--out", default=str(R / "work/pool_human_replay"))
    ap.add_argument("--workdir", default="", help="並走時必須(compe の複製先)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=0)
    ap.add_argument("--settle", type=int, default=10, help="公式と同じ: zero action×10 が基準位置")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    if a.workdir:
        import shutil
        wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
        if not (wd / "compe").exists():
            shutil.copytree(R / "compe", wd / "compe")
        sys.path.insert(0, str(wd))

    files = sorted(Path(a.pool).glob("*.npz"))
    if a.limit:
        idx = [round(i * (len(files) - 1) / (a.limit - 1)) for i in range(a.limit)]
        files = [files[i] for i in sorted(set(idx))]
    metas = {f: json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in files}
    csvp = (Path(a.workdir) if a.workdir else R) / "compe/t1/T1_TASKS.csv"
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["task_num", "task_id", "instruction", "libero_plus_id",
                                "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, f in enumerate(files):
            m = metas[f]
            w.writerow({"task_num": i, "task_id": m["task_id"], "instruction": m["instruction"],
                        "libero_plus_id": i, "suite": m.get("suite", "libero_90"),
                        "category": "Human Demo", "difficulty_level": ""})
    print(f"T1_TASKS.csv に {len(files)} タスク", flush=True)

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def fwd_goal(bddl_file):
        text = Path(bddl_file).read_text()
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S)
        gm = re.findall(r"\((On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        return gm[0][1] if gm else None

    tot_try = tot_ok = tot_col = 0
    t0 = time.time()
    for fi, f in enumerate(files, 1):
        m = metas[f]; info = infos.get(m["task_id"])
        out_name = f"{f.stem[:120]}__fwd.npz"
        if info is None or (out / out_name).exists():
            continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            obj_name = fwd_goal(info.bddl_file)
            env = em.create_env(info)
        except Exception as e:
            print(f"[{fi}] 環境失敗 {type(e).__name__}: {str(e)[:100]}", flush=True); continue
        d = np.load(f, allow_pickle=True)
        eps = {}; n_try = n_ok = n_col = 0
        for i, e in enumerate(m["episodes"]):
            if a.per_task and i >= a.per_task:
                break
            if f"action_{i}" not in d.files or f"initstate_{i}" not in d.files:
                continue
            n_try += 1
            try:
                fwd = np.asarray(d[f"action_{i}"], np.float32)
                env.reset()
                env.sim.set_state_from_flattened(np.asarray(d[f"initstate_{i}"]))
                env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(a.settle):
                    obs, _, _, _ = env.step(np.zeros(dim))
                # 公式の衝突: 対象物以外の物体が 1mm 動いたら衝突(毎stepの最大変位)
                # ★ 公式(rollout.py:105-107,241)は obj_of_interest を除いた物体の最大変位で判定。
                #   *_to_robot0_eef_pos は相対座標なので除く(含めると全本が衝突になる。実測10/10)。
                others0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                           if k.endswith("_pos") and not k.startswith("robot0")
                           and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                dmax = {}
                front, wrist, states, acts = [], [], [], []
                done = False
                for t in range(len(fwd)):
                    f_, w_, s_ = snap(obs)
                    front.append(f_); wrist.append(w_); states.append(s_); acts.append(fwd[t].copy())
                    obs, _, done, _ = env.step(fwd[t])
                    for k, v in others0.items():
                        c = obs.get(k + "_pos")
                        if c is not None:
                            dmax[k] = max(dmax.get(k, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
                    if done:
                        break
                col = any(v > 0.001 for v in dmax.values())
                n_col += int(col)
                if not done:
                    continue
                eps[len(eps)] = (front, wrist, states, acts,
                                 {"ep": len(eps), "src_ep": i, "seed": int(e.get("seed", i)),
                                  "success": True, "collided": bool(col), "steps": len(acts),
                                  "src": e.get("src", f"demo_{i}")})
                n_ok += 1
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:60]}", flush=True)
        env.close()
        if eps:
            payload = {"meta": json.dumps({
                "task_id": m["task_id"], "category": "Human Demo", "suite": m.get("suite", "libero_90"),
                "instruction": m["instruction"], "src_pool": a.pool, "harvest": "human_replay_v1",
                "episodes": [v[4] for v in eps.values()]})}
            for k, (fr, wr, st, ac, _) in eps.items():
                payload[f"front_{k}"] = np.asarray(fr, dtype=object)
                payload[f"wrist_{k}"] = np.asarray(wr, dtype=object)
                payload[f"state_{k}"] = np.asarray(st, np.float32)
                payload[f"action_{k}"] = np.asarray(ac, np.float32)
            np.savez_compressed(out / out_name, **payload)
        tot_try += n_try; tot_ok += n_ok; tot_col += n_col
        print(f"[{fi}/{len(files)}] {m['task_id'][:60]} done {n_ok}/{n_try} 衝突 {n_col} "
              f"累計 {tot_ok}/{tot_try} {(time.time()-t0)/fi:.0f}秒/ファイル", flush=True)
    print(f"=== 再生 {tot_ok}/{tot_try}(衝突つき {tot_col}) → {out} ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""順方向の**成功軌跡**から、逆転タスクに必要な幾何を採取する。

## 何を採るか
逆転タスクは「置き場にある物体を掴んで元の場所へ戻す」。必要なのは

  ① 置き場にある物体の**掴み姿勢** (r, theta, dz, yaw)
  ② 元の場所へ**衝突せずに入る経路**

①は順方向デモの**運搬の最後**にそのまま入っている。物体は置き場に載り、
指はその物体を掴んだままそこにある。②は順方向の**掴む直前の接近**を
逆に辿ればよい（順方向で通れた以上、逆も通れる）。

## なぜ既存の統計では駄目だったか
F33★② は運搬中の median(obj-ee) を使い「中心掴み」に見えて全滅した。
**θ が試行ごとに違うので中央値を取ると打ち消し合って r≈0 になる**。
掴み姿勢は試行ごとに個別に読まないと壊れる。ここではエピソード単位で出す。

    python work/harvest_grasp.py --limit 20 --out work/grasp_harvest.json
"""
from __future__ import annotations

import argparse, csv, json, os, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def yaw_of(q):
    """robosuite の xyzw クォータニオンからワールド z 軸まわりの角度。
    scripted_pick_place._dyaw と同じ式にする（表をそのまま渡せるように）。"""
    x, y, z, w = np.asarray(q, np.float64)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def obj_keys(obs):
    return [k[:-4] for k in obs
            if k.endswith("_pos") and not k.startswith("robot0")
            and not k.endswith("_to_robot0_eef_pos")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_pi05"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--eps", type=int, default=2, help="タスクあたり最大エピソード数")
    ap.add_argument("--shard", default="", help="i/n")
    ap.add_argument("--per-task", type=int, default=0,
                    help="同じ命令（摂動違い）から採る npz の上限。0 で無制限")
    ap.add_argument("--out", default=str(R / "work/grasp_harvest.json"))
    ap.add_argument("--save-endstate", default="",
                    help="運搬終端の sim state を保存する（逆転タスクの初期状態）")
    ap.add_argument("--workdir", default="",
                    help="シャード専用の compe パッケージ置き場。"
                         "★ compe/t1/T1_TASKS.csv は固定パスなので、並列実行すると"
                         "  互いの登録タスクを上書きし合って全滅する")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")

    if a.workdir:
        import shutil
        wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
        if not (wd / "compe").exists():
            shutil.copytree(R / "compe", wd / "compe")
        sys.path.insert(0, str(wd))          # ★ R より前に置く

    files = sorted(Path(a.pool).glob("*.npz"))
    if a.per_task:
        # ★ 摂動違いは同じ命令の水増し。命令ごとに上限を付けて型の幅を優先する
        import collections
        cnt, keep = collections.Counter(), []
        _P = re.compile(r"_(table|light|view|noise|init|initstate)[_0-9].*$")
        for f in files:
            base = _P.sub("", f.stem).rsplit("_", 1)[0]
            if cnt[base] < a.per_task:
                cnt[base] += 1; keep.append(f)
        files = keep
        print(f"命令 {len(cnt)} 種 / 上限 {a.per_task} 本 → npz {len(files)}", flush=True)
    if a.shard:
        i, n = (int(v) for v in a.shard.split("/"))
        files = files[i::n]
    files = files[:a.limit]

    tc = json.load(open(Path.home() /
                        "dev/LIBERO-plus/libero/libero/benchmark/task_classification.json"))
    suite_of = {t["name"]: sk for sk, ts in tc.items() for t in ts}
    _STRIP = re.compile(r"_(table|light|view|noise|init|initstate)[_0-9].*$")
    want = []
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        tid = m["task_id"]
        su = suite_of.get(tid) or suite_of.get(_STRIP.sub("", tid)) or "libero_10"
        want.append((tid, m["instruction"], m.get("category", ""), su))
    csvp = (Path(a.workdir) if a.workdir else R) / "compe/t1/T1_TASKS.csv"
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["task_num", "task_id", "instruction", "libero_plus_id",
                                "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, (tid, ins, cat, su) in enumerate(want):
            w.writerow({"task_num": i, "task_id": tid, "instruction": ins,
                        "libero_plus_id": i, "suite": su, "category": cat,
                        "difficulty_level": ""})

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, PerturbationConfig, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    print(f"登録タスク {len(infos)} / npz {len(files)}", flush=True)

    rows, t0 = [], time.time()
    for fi, f in enumerate(files, 1):
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        info = infos.get(m["task_id"])
        if info is None:
            continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            init = em.get_perturbed_init_states(info, PerturbationConfig(), len(m["episodes"]))
        except Exception as e:
            print(f"[{fi}] 環境失敗 {type(e).__name__}", flush=True); continue

        n_ep = 0
        for i, e in enumerate(m["episodes"]):
            if not e.get("success") or n_ep >= a.eps:
                continue
            n_ep += 1
            acts = np.asarray(d[f"action_{i}"], np.float32)
            try:
                env.reset()
                env.sim.set_state_from_flattened(init[i % len(init)])
                env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                names = obj_keys(obs)
                ee, qs, ops, grip = [], [], [], []
                ee.append(np.asarray(obs["robot0_eef_pos"], np.float64).copy())
                qs.append(np.asarray(obs["robot0_eef_quat"], np.float64).copy())
                ops.append({k: np.asarray(obs[f"{k}_pos"], np.float64).copy() for k in names})
                grip.append(-1.0)
                done = False
                for t in range(len(acts)):
                    obs, _, done, _ = env.step(acts[t])
                    ee.append(np.asarray(obs["robot0_eef_pos"], np.float64).copy())
                    qs.append(np.asarray(obs["robot0_eef_quat"], np.float64).copy())
                    ops.append({k: np.asarray(obs[f"{k}_pos"], np.float64).copy() for k in names})
                    grip.append(float(acts[t, 6]))
                    if done:
                        break
                T = len(ee)
                # 動かされた物体＝始点終点の変位が最大のもの
                disp = {k: float(np.linalg.norm(ops[-1][k] - ops[0][k])) for k in names}
                moved = max(disp, key=disp.get)
                if disp[moved] < 0.03:
                    rows.append({"task": m["task_id"], "ep": i, "skip": "動いた物体なし"})
                    continue
                # 運搬区間: グリッパが閉じていて、かつ obj-ee が一定
                off = np.array([ops[t][moved] - ee[t] for t in range(T)])
                closed = np.array([g > 0 for g in grip])
                stable = np.ones(T, bool)
                for t in range(1, T):
                    stable[t] = np.linalg.norm(off[t] - off[t - 1]) < 0.005
                carry = closed & stable
                idx = np.flatnonzero(carry)
                if len(idx) < 5:
                    rows.append({"task": m["task_id"], "ep": i, "skip": "運搬区間なし"})
                    continue
                # 最後の連続した運搬区間
                brk = np.flatnonzero(np.diff(idx) > 3)
                s = idx[brk[-1] + 1] if len(brk) else idx[0]
                epred = idx[-1]
                y0 = yaw_of(qs[0])

                def pose_at(t):
                    dv = ee[t] - ops[t][moved]
                    return {"r": float(np.hypot(dv[0], dv[1])),
                            "theta": float(np.arctan2(dv[1], dv[0])),
                            "dz": float(dv[2]),
                            "yaw": float((yaw_of(qs[t]) - y0 + np.pi) % (2 * np.pi) - np.pi)}

                rows.append({
                    "task": m["task_id"], "ep": i, "instruction": m["instruction"],
                    "object": moved, "interest": sorted(interest),
                    "T": T, "carry": [int(s), int(epred)],
                    "grasp": pose_at(int(s)),          # 掴んだ直後
                    "deposit": pose_at(int(epred)),    # 置き場に載せた瞬間 ← 逆転の掴み姿勢
                    "obj_start": ops[0][moved].round(4).tolist(),
                    "obj_end": ops[-1][moved].round(4).tolist(),
                    "done": bool(done),
                })
                if a.save_endstate and done:
                    sd = Path(a.save_endstate); sd.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(sd / f"{m['task_id']}__ep{i}.npz",
                                        state=np.asarray(env.sim.get_state().flatten()),
                                        task_id=m["task_id"], ep=i, object=moved)
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:70]}", flush=True)
        env.close()
        print(f"[{fi}/{len(files)}] {m['task_id'][:44]} 採取 {len(rows)} "
              f"{(time.time()-t0)/fi:.1f}秒/タスク", flush=True)

    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    ok = [r for r in rows if "grasp" in r]
    print(f"\n採取 {len(ok)} / 再生 {len(rows)}  → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

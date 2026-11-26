#!/usr/bin/env python3
"""記録済みの行動列を環境で再生し、**物体がどこに行ったか**を読む。

    python work/replay_probe.py --limit 20            # そのまま再生（案①用）
    python work/replay_probe.py --limit 20 --reverse  # 時間反転して再生（案②用）

## なぜ要るか
npz にはロボットの state（EE 位置・姿勢・グリッパ）しか入っておらず、
**物体の位置が記録されていない**。案①〜④のどれも「物体がどうなったか」を
知らないと成立しないので、再生して読むしかない。
初期状態は決定的（`indices = arange % n_available`）なので再生は成立する。

## 時間反転（--reverse）の考え方
成功デモは「机 → 皿/籠/棚」。EE 軌跡を逆順に辿れば「皿/籠/棚 → 机」になる。
行動は **EE の差分**（OSC_POSE）なので、逆順にして符号を反転すれば経路を戻れる。
グリッパは掴む/離すが入れ替わるので、その列だけ別に反転する。

    元:  a[0..T-1]   grip[0..T-1]
    逆:  -a[T-1..0]  grip を反転した列

**成立するとは限らない**（把持と解放は物理的に非対称）。だから再生して確かめる。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def final_object_report(env, interest: set[str], obs) -> dict:
    """対象物が最終的にどこにあり、何に載っているかを返す。"""
    out = {}
    for name in interest:
        key = f"{name}_pos"
        if key in obs:
            out[name] = np.asarray(obs[key]).round(4).tolist()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_pi05"))
    ap.add_argument("--limit", type=int, default=20, help="タスク数")
    ap.add_argument("--reverse", action="store_true", help="時間反転して再生する")
    ap.add_argument("--save-endstate", default="",
                    help="第1相で目標に到達したエピソードの**終端 sim state** を保存する。"
                         "これが逆転タスクの初期状態になる（案③）")
    ap.add_argument("--two-phase", action="store_true",
                    help="順方向を再生してから、続けて反転を適用する（案②の本検証）。"
                         "元の記録と一致させる必要が無く、自己完結した検証になる")
    ap.add_argument("--success-only", action="store_true", default=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "glfw")

    # ★ get_task_infos("libero_t1") は compe/t1/T1_TASKS.csv に書かれたものしか
    #   解決しない（collect_dpo も収集のたびにこの CSV を書き直している）。
    #   再生したいタスクを先に書き込んでから EnvironmentManager を作る。
    files = sorted(Path(a.pool).glob("*.npz"))[:a.limit]
    # ★ suite（problem_folder）を空にすると init ファイルの探索先が決まらず
    #   FileNotFoundError になる。task_classification.json から正しい suite を引く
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
    import csv as _csv
    csvp = R / "compe/t1/T1_TASKS.csv"
    with open(csvp, "w", newline="") as fh:
        w = _csv.DictWriter(fh, ["task_num", "task_id", "instruction", "libero_plus_id",
                                 "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, (tid, ins, cat, su) in enumerate(want):
            w.writerow({"task_num": i, "task_id": tid, "instruction": ins,
                        "libero_plus_id": i, "suite": su, "category": cat,
                        "difficulty_level": ""})
    print(f"T1_TASKS.csv に {len(want)} タスクを書いた")

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest

    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    print(f"登録タスク {len(infos)}")

    rows, t0 = [], time.time()
    n_saved = [0]
    for fi, f in enumerate(files, 1):
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        info = infos.get(m["task_id"])
        if info is None:
            print(f"[{fi}/{len(files)}] 未登録: {m['task_id'][:48]}"); continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            from pipeline.environment import PerturbationConfig
            init = em.get_perturbed_init_states(info, PerturbationConfig(), len(m["episodes"]))
        except Exception as e:
            print(f"[{fi}/{len(files)}] 環境失敗 {type(e).__name__}"); continue

        for i, e in enumerate(m["episodes"]):
            if a.success_only and not e["success"]:
                continue
            acts = np.asarray(d[f"action_{i}"], dtype=np.float32)
            if a.reverse:
                # EE 差分を逆順・符号反転。グリッパ列だけ別に反転
                rev = -acts[::-1].copy()
                rev[:, 6] = acts[::-1, 6]
                # ★ F31-R: グリッパは絶対指令(−1開/+1閉)なので反転列を**そのまま**使う。
                #   旧実装は符号まで反転しており、掴む瞬間に開く列になっていた（F31棄却の真因の疑い）
                acts = rev
            try:
                env.reset()
                env.sim.set_state_from_flattened(init[i % len(init)])
                env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                p_start = final_object_report(env, interest, obs)

                fwd = np.asarray(d[f"action_{i}"], dtype=np.float32)
                done = False
                if a.two_phase:
                    # 第1相: 順方向をそのまま再生（物体を皿/籠へ）
                    for t in range(len(fwd)):
                        obs, _, done, _ = env.step(fwd[t])
                        if done:
                            break
                    p_mid = final_object_report(env, interest, obs)
                    reached = bool(done)
                    # ★ 到達した状態＝物体が皿/籠の上にある状態。
                    #   これを保存すると、そのまま逆転タスクの初期状態になる
                    if reached and a.save_endstate:
                        sd = Path(a.save_endstate); sd.mkdir(parents=True, exist_ok=True)
                        st = np.asarray(env.sim.get_state().flatten())
                        np.savez_compressed(sd / f"{m['task_id']}__ep{i}.npz",
                                            state=st, task_id=m["task_id"], ep=i,
                                            objects=json.dumps(p_mid))
                        n_saved[0] += 1
                    # 第2相: そこから反転を適用（物体を机へ戻す）
                    rev = -fwd[::-1].copy()
                    rev[:, 6] = fwd[::-1, 6]   # ★ F31-R: グリッパは符号反転しない
                    for t in range(len(rev)):
                        obs, _, _, _ = env.step(rev[t])
                    p_end = final_object_report(env, interest, obs)
                    # 「戻った」= 対象物が開始位置の近傍に帰っている
                    back = {}
                    for k, v in p_end.items():
                        if k in p_start:
                            back[k] = float(np.linalg.norm(np.array(v) - np.array(p_start[k])))
                    rows.append({"task": m["task_id"], "ep": i, "mode": "two_phase",
                                 "orig_success": bool(e["success"]),
                                 "phase1_done": reached,
                                 "start": p_start, "mid": p_mid, "end": p_end,
                                 "back_dist": back})
                else:
                    for t in range(len(acts)):
                        obs, _, done, _ = env.step(acts[t])
                        if done:
                            break
                    rows.append({"task": m["task_id"], "ep": i, "reverse": a.reverse,
                                 "orig_success": bool(e["success"]), "done": bool(done),
                                 "steps": t + 1,
                                 "objects": final_object_report(env, interest, obs)})
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:60]}")
        env.close()
        el = time.time() - t0
        print(f"[{fi}/{len(files)}] {m['task_id'][:44]} 累計 {len(rows)} 本 "
              f"{el/fi:.1f}秒/タスク", flush=True)

    n = len(rows)
    if n and a.two_phase:
        p1 = sum(r["phase1_done"] for r in rows)
        ok = [r for r in rows if r["phase1_done"]]
        print(f"\n再生 {n} 本 / 第1相で目標到達 {p1} 本 ({100*p1/n:.0f}%)")
        if ok:
            ds = [min(r["back_dist"].values()) for r in ok if r["back_dist"]]
            if ds:
                ds = np.array(ds)
                print(f"第2相の「開始位置への戻り距離」 中央値 {np.median(ds):.3f}m / "
                      f"5cm以内 {100*(ds<0.05).mean():.0f}% / 10cm以内 {100*(ds<0.10).mean():.0f}%")
                print("  → 5cm以内なら時間反転が物理的に成立している候補")
    elif n:
        dn = sum(r["done"] for r in rows)
        print(f"\n再生 {n} 本 / done 判定 {dn} 本 ({100*dn/n:.1f}%)"
              f"{'  ← 時間反転' if a.reverse else '  ← そのまま再生（元の成功率と一致すべき）'}")
    if a.save_endstate:
        print(f"終端 sim state を {n_saved[0]} 件保存 → {a.save_endstate}"
              f"（逆転タスクの初期状態として使う）")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"書き出し {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

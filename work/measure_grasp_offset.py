#!/usr/bin/env python3
"""順方向デモを再生し、**把持が成立した瞬間の EE→物体 相対ベクトル**を実測する。

    python work/measure_grasp_offset.py --limit 8

## なぜ要るか
`robot0_eef_pos` は指の間ではなく手先フレームの原点なので、
「物体中心の何 cm 上を狙えば掴めるか」は推測では決まらない。
成功デモでは必ず把持が成立しているので、そこから読み取る。

## 判定
物体が EE に**追従し始めた**時刻＝把持成立。
相対ベクトル `obj - ee` が数ステップ連続でほぼ一定になった点を探す。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_pi05"))
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")

    # ★ ソート順に先頭から採ると 1 物体に偏る（実測: 150本すべて moka_pot だった）。
    #   プール全体から等間隔で拾って物体の多様性を確保する
    _all = sorted(Path(a.pool).glob("*.npz"))
    step = max(1, len(_all) // max(1, a.limit))
    files = _all[::step][:a.limit]
    tc = json.load(open(Path.home() /
                        "dev/LIBERO-plus/libero/libero/benchmark/task_classification.json"))
    suite_of = {t["name"]: sk for sk, ts in tc.items() for t in ts}
    STRIP = re.compile(r"_(table|light|view|noise|init|initstate)[_0-9].*$")

    want = []
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        tid = m["task_id"]
        want.append((tid, m["instruction"], m.get("category", ""),
                     suite_of.get(tid) or suite_of.get(STRIP.sub("", tid)) or "libero_10"))
    with open(R / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["task_num", "task_id", "instruction", "libero_plus_id",
                                "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, (tid, ins, cat, su) in enumerate(want):
            w.writerow({"task_num": i, "task_id": tid, "instruction": ins,
                        "libero_plus_id": i, "suite": su, "category": cat,
                        "difficulty_level": ""})

    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}

    offsets, grip_at, per_obj = [], [], {}
    for fi, f in enumerate(files, 1):
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        info = infos.get(m["task_id"])
        if info is None:
            continue
        try:
            interest = list(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            init = em.get_perturbed_init_states(info, PerturbationConfig(), len(m["episodes"]))
        except Exception:
            continue
        for i, e in enumerate(m["episodes"]):
            if not e["success"]:
                continue
            acts = np.asarray(d[f"action_{i}"], np.float32)
            try:
                env.reset()
                env.sim.set_state_from_flattened(init[i % len(init)])
                env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                # ★ obj_of_interest には皿など**静止物も含まれる**。
                #   掴まれるのは「最も動いた物体」なので、全候補を記録してから選ぶ
                tracks = {o: [] for o in interest}
                ees, grips = [], []
                for t in range(len(acts)):
                    obs, _, done, _ = env.step(acts[t])
                    for o in interest:
                        k = f"{o}_pos"
                        if k in obs:
                            tracks[o].append(np.asarray(obs[k]).copy())
                    ees.append(np.asarray(obs["robot0_eef_pos"]).copy())
                    grips.append(float(acts[t][6]))
                    if done:
                        break
                moved = {o: (np.ptp(np.asarray(v), axis=0).sum() if len(v) > 1 else 0.0)
                         for o, v in tracks.items() if v}
                if not moved:
                    continue
                target_obj = max(moved, key=moved.get)
                if moved[target_obj] < 0.05:      # 5cm も動いていないなら把持していない
                    continue
                rel = np.asarray(tracks[target_obj]) - np.asarray(ees)
                if len(rel) < 30:
                    continue
                # ★ グリッパ**指令**は把持成立を意味しない（実測: 指令時点で 34cm 離れていた）。
                #   「物体が動いている間」= 掴まれて運ばれている間、が最も直接的な証拠。
                obj_arr = np.asarray(tracks[target_obj])
                obj_mv = np.linalg.norm(np.diff(obj_arr, axis=0), axis=1)
                carry = np.where(obj_mv > 0.001)[0]
                if len(carry) < 20:
                    continue
                offsets.append(np.median(rel[carry], axis=0))
                grip_at.append(int(carry[0]))
                per_obj.setdefault(target_obj, []).append(np.median(rel[carry], axis=0))
            except Exception:
                pass
        env.close()
        print(f"[{fi}/{len(files)}] 累計 {len(offsets)} 本", flush=True)

    if not offsets:
        print("★ 把持の成立点を検出できなかった")
        return 1
    o = np.asarray(offsets)
    print(f"\n把持成立時の EE→物体 相対ベクトル（{len(o)} 本）")
    print(f"  中央値 dx={np.median(o[:,0]):+.4f} dy={np.median(o[:,1]):+.4f} dz={np.median(o[:,2]):+.4f}")
    print(f"  ばらつき(IQR) {np.percentile(o,75,axis=0)-np.percentile(o,25,axis=0)}")
    # ★ 物体ごとの中央値。フライパンのように中心が平らな物体は
    #   全体中央値では掴めない（実測: 相対ベクトルは狙い通りでも一度も動かなかった）
    import json as _json
    tbl = {k: np.median(np.asarray(v), axis=0).round(4).tolist()
           for k, v in per_obj.items() if len(v) >= 2}
    if tbl:
        print(f"\n物体ごとの把持オフセット（2 本以上取れたもの {len(tbl)} 種）")
        for k, v in sorted(tbl.items()):
            print(f"  {k:30} {v}  (n={len(per_obj[k])})")
        dst = R / "work/grasp_offsets.json"
        dst.write_text(_json.dumps(tbl, indent=1))
        print(f"書き出し {dst}")
    print(f"\n→ scripted policy は EE を『物体 - この中央値』へ動かせば掴める")
    print(f"   → 把持位置は物体中心の {-np.median(o[:,2]):+.4f} m（正なら物体の上）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

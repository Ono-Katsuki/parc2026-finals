#!/usr/bin/env python3
"""ベンチ l90b の全タスクが評価と同じ手順で動くかを点検する(2026-09-30)。方策は使わない。
collect_dpo と同じく T1_TASKS.csv を tc_l90.json から作り、pipeline の EnvironmentManager で env を作って
init を入れ、10 step 静止 → さらに 60 step 零行動で非対象物が 1mm 以上動かないか・画像が暗すぎないかを見る。
    ./venv/bin/python work/l90b_check.py
"""
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
EV = R / "work/evalcfg"


def main():
    only = [x for x in os.environ.get("L90B_ONLY", "").split(",") if x]   # 試す id を絞る(差し替え候補の点検用)
    tasks = only or [l.strip() for l in open(EV / "l90b_tasks.txt") if l.strip()]
    tc = json.load(open(EV / "tc_l90.json"))
    cat = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    miss = [t for t in tasks if t not in cat]
    if miss:
        raise SystemExit(f"★ tc_l90.json に無い {len(miss)}: {miss[:3]}")
    wd = Path("/tmp/l90b_check"); wd.mkdir(exist_ok=True)
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    rows = [{"task_num": i, "task_id": t, "instruction": "", "libero_plus_id": i, "suite": cat[t][0], "category": cat[t][1],
             "difficulty_level": ""} for i, t in enumerate(tasks)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    bad = []; per = Counter()
    for k, t in enumerate(tasks):
        try:
            info = infos[t]; env = em.create_env(info)
            interest = set(parse_obj_of_interest(info.bddl_file))
            init = em.get_perturbed_init_states(info, PerturbationConfig(), 2)
            env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            p0 = {kk: np.asarray(obs[kk]).copy() for kk in obs if kk.endswith("_pos") and not kk.startswith("robot0")
                  and not kk.endswith("_to_robot0_eef_pos") and kk[:-4] not in interest}
            mx = 0.0
            for _ in range(60):
                obs, _, _, _ = env.step(np.zeros(dim))
                for kk, v in p0.items():
                    mx = max(mx, float(np.sum(np.abs(np.asarray(obs[kk]) - v))))
            br = float(np.asarray(obs["agentview_image"]).mean())
            env.close()
            ok = mx <= 1e-3 and br >= 10
            per[(cat[t][1], ok)] += 1
            if not ok:
                bad.append((t, round(mx * 1000, 2), round(br, 1)))
        except Exception as ex:
            bad.append((t, f"{type(ex).__name__}: {str(ex)[:80]}", None)); per[(cat[t][1], False)] += 1
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(tasks)}", flush=True)
    print("カテゴリ別(通る/通らない):", {c: (per[(c, True)], per[(c, False)]) for c in sorted({c for c, _ in per})})
    print(f"通らない {len(bad)}:", *bad[:10], sep="\n  ")


if __name__ == "__main__":
    main()

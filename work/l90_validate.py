#!/usr/bin/env python3
"""LIBERO-90 変種(l90_make_variants.py の出力)を方策抜きで検査する(2026-09-29)。

公式 pipeline/rollout.py と同じ手順: reset → init 注入 → forward → ゼロ行動 10 step の「あと」を基準に、
対象外の物体(obj_of_interest 以外の *_pos)の L1 変位を、さらにゼロ行動 --steps step 見る。
1mm を超えたら「静止だけで衝突」= 方策と無関係に必ず 0 になる変種。env 生成の失敗も数える。
--png で各カテゴリ先頭の正面画像を保存し、照明・背景・視点が本当に変わっているかを目で確かめる。

使い方: ./venv/bin/python work/l90_validate.py --per-cat 12 --png /tmp/l90_png --out work/evalcfg/l90_validate.json
"""
import argparse
import collections
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc_l90.json"))
    ap.add_argument("--ids", default="", help="検査する task_id の一覧ファイル(無ければ --per-cat で抽選)")
    ap.add_argument("--per-cat", type=int, default=12)
    ap.add_argument("--inits", type=int, default=1, help="タスクごとに見る init の数")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--png", default="")
    ap.add_argument("--out", default=str(R / "work/evalcfg/l90_validate.json"))
    a = ap.parse_args()

    tc = json.load(open(a.tc)); (suite, items), = tc.items()
    cat_of = {t["name"]: t["category"] for t in items}
    if a.ids:
        ids = [l.strip() for l in open(a.ids) if l.strip()]
    else:
        rng = random.Random(a.seed); by = collections.defaultdict(list)
        for t in items:
            by[t["category"]].append(t["name"])
        ids = [n for c in sorted(by) for n in rng.sample(by[c], min(a.per_cat, len(by[c])))]

    # register は import 時に PARC_T1_TASKS_CSV を読むので、先に書いてから pipeline を import する
    csv_path = Path("/tmp/l90_validate_tasks.csv")
    lp = Path(os.environ.get("PARC_LIBERO", Path.home() / "dev/LIBERO-plus")) / "libero/libero/bddl_files" / suite
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["task_num", "task_id", "instruction", "libero_plus_id", "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, n in enumerate(ids):
            base = n.split("_view_")[0]
            txt = (lp / f"{base}.bddl").read_text()
            ins = " ".join(txt.split("(:language", 1)[1].split(")", 1)[0].split()).strip('"') if "(:language" in txt else base
            w.writerow({"task_num": i, "task_id": n, "instruction": ins, "libero_plus_id": i, "suite": suite,
                        "category": cat_of.get(n, "?"), "difficulty_level": ""})
    os.environ["PARC_T1_TASKS_CSV"] = str(csv_path)
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest

    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True)
    res, shot = [], set()
    t0 = time.time()
    for k, n in enumerate(ids, 1):
        cat = cat_of.get(n, "?"); r = {"task_id": n, "category": cat}
        info = infos.get(n)
        if info is None:
            r["error"] = "未登録"; res.append(r); print(f"[{k}/{len(ids)}] ★ 未登録 {n[:70]}"); continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            inits = em.get_perturbed_init_states(info, PerturbationConfig(), a.inits)
            worst = 0.0; worst_obj = ""
            for ii in range(a.inits):
                env.reset(); env.sim.set_state_from_flattened(inits[ii]); env.sim.forward()
                z = np.zeros(env.robots[0].action_dim)
                for _ in range(10):
                    obs, _, _, _ = env.step(z)
                if ii == 0:
                    r["bright"] = float(np.asarray(obs["agentview_image"]).mean())
                if a.png and cat not in shot and ii == 0:
                    from PIL import Image
                    Image.fromarray(np.asarray(obs["agentview_image"])[::-1]).save(Path(a.png) / f"{cat.replace(' ', '_')}.png")
                    shot.add(cat)
                p0 = {q[:-4]: np.asarray(obs[q]).copy() for q in obs
                      if q.endswith("_pos") and not q.startswith("robot0") and not q.endswith("_to_robot0_eef_pos")
                      and q[:-4] not in interest}
                for _ in range(a.steps):
                    obs, _, done, _ = env.step(z)
                    for q, v in p0.items():
                        d = float(np.sum(np.abs(np.asarray(obs[q + "_pos"]) - v)))
                        if d > worst:
                            worst, worst_obj = d, q
            r.update(max_disp=worst, obj=worst_obj, n_watch=len(p0), done_idle=bool(done))
            env.close()
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        res.append(r)
        flag = "★ " if r.get("error") or r.get("max_disp", 0) > 1e-3 else ""
        msg = r.get("error") or "%.2fmm %s 明るさ %.0f" % (1000 * r["max_disp"], r["obj"], r.get("bright", -1))
        print(f"[{k}/{len(ids)}] {flag}{cat[:12]:12s} {n[-60:]:60s} {msg}", flush=True)
    json.dump(res, open(a.out, "w"), indent=0)
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in res:
        b = by[r["category"]]; b[0] += 1
        b[1] += bool(r.get("error")); b[2] += (not r.get("error")) and r.get("max_disp", 0) > 1e-3
    print(f"\n{time.time()-t0:.0f} 秒。カテゴリ別 [本数, env 失敗, 静止で 1mm 超]:")
    for c, b in sorted(by.items()):
        print(f"  {c:22s} {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

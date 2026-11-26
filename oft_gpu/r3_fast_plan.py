#!/usr/bin/env python3
"""★ 10/31 長い課題の速い手本を見た目の全変種へ(移植の一覧)。記録 records/2026-10-30/r3x.md。
r3t1m 24k の失敗 46 のうち 32 は 200 step 以上の手本の課題の時間切れ(LR6 の手本 278〜297 step など、覚えた π は手本より少し遅い)。
最短路の先生(pp_direct)は LR5 213・LR6 217 step で解く(OFT の手本は 232〜285)。これを滑らかにした版(ppds5〜7)を、同じ基タスクの
見た目の全変種(照明・背景・ノイズ・カメラ。物理が同じ)へ移植する一覧を作る。元は基タスクごとに step + 5×手先 jerk が最小の成功。
  usage: r3_fast_plan.py $P <tc.json> --src ppds5_i0 ppds6_i0 ppds7_i0 --out tplfast
"""
import argparse, collections, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--src", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cats", default="Background Textures,Light Conditions,Sensor Noise,Camera Viewpoints")
a = ap.parse_args()
KIT = "/work/kit" if os.path.exists("/work/kit") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f"{KIT}/work/teacher", KIT, f"{KIT}/work"]
from tv1_common import base_of_name  # noqa: E402

P = a.P.rstrip("/") + "/"
cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
DST = tuple(c.strip() for c in a.cats.split(","))
best = {}
for g in a.src:
    for f in glob.glob(P + "r3gen/" + g + "/*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        if int(m.get("init_off") or 0) != 0 or not e.get("success") or e.get("collided"):
            continue
        if cat.get(m["task_id"]) not in DST:   # 元も見た目の変種(物理が素と同じ)に限る
            continue
        s = np.asarray(z["state_0"], np.float64)
        if len(s) >= 300 or len(s) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(s[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        b = base_of_name(m["task_id"]); k = len(s) + 5 * ej
        if b not in best or k < best[b][0]:
            best[b] = (k, f, len(s), ej, g)
plan = {}
for t, c in cat.items():
    b = base_of_name(t)
    if c in DST and b in best and not best[b][1].endswith("/" + t + ".npz"):
        plan[t] = [best[b][1], 0]
json.dump(plan, open(P + a.out + ".json", "w"))
open(P + a.out + ".txt", "w").write("\n".join(sorted(plan)) + "\n")
for b, (k, f, n, ej, g) in best.items():
    print(f"{b[:80]}: 元 {g}/{os.path.basename(f)[:40]}… {n} step・手先 jerk {ej:.2f} → {sum(base_of_name(t) == b for t in plan)} 課題")
print(f"{len(plan)} 課題 → {P}{a.out}.json")

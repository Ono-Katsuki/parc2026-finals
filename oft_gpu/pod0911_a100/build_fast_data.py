#!/usr/bin/env python3
"""自己ロールアウト(collect_dpo 出力 npz)のプール群から OFT 学習用 DATA ディレクトリを作る。
   採用: 成功 ∧ 非衝突 ∧ 非時間切れ。--jerk-drop で jerk 上位の割合を除外(make_mix と同じ趣旨)。
   ★ 学習器(古い kit)は SELECT.json を読まないので、採用エピソードだけを実体の npz に書き出す(キーは 0 から振り直し、meta.episodes も絞る)。
   category は npz meta、suite は tc.json の name 一致(無ければ接尾辞を剥いで再引き)。
   usage: build_fast_data.py --pools a,b --out DATA --tc kit/work/evalcfg/tc.json [--jerk-drop 0.25]"""
import argparse, glob, json, os, re, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--pools", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tc", required=True)
ap.add_argument("--jerk-drop", type=float, default=0.0); ap.add_argument("--max-steps", type=int, default=300)
a = ap.parse_args()
tc = json.load(open(a.tc)); name2suite = {t["name"]: s for s, L in tc.items() for t in L}
SUF = re.compile(r"(_table_\d+|_light_\d+|_noise_\d+|_language_\d+.*|_level\d+_sample\d+|_view_\d+_\d+_\d+_\d+_\d+_initstate_\d+)$")
base2suite = {}
for s, L in tc.items():
    for t in L: base2suite.setdefault(SUF.sub("", t["name"]), s)
def suite_of(tid):
    return name2suite.get(tid) or base2suite.get(SUF.sub("", tid), "unknown")
rows = []   # (file, ep_idx, jerk)
metas = {}
for pool in a.pools.split(","):
    for f in sorted(glob.glob(os.path.join(pool, "*.npz"))):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); metas[f] = m
        for i, e in enumerate(m["episodes"]):
            if e.get("success") and not e.get("collided") and e.get("steps", 0) < a.max_steps and f"action_{i}" in z.files:
                rows.append((f, i, float(e.get("jerk", 0.0))))
n_all = len(rows)
if a.jerk_drop > 0 and rows:
    thr = np.quantile([r[2] for r in rows], 1 - a.jerk_drop); rows = [r for r in rows if r[2] <= thr]
keep = {}
for f, i, j in rows: keep.setdefault(f, []).append(i)
os.makedirs(a.out, exist_ok=True); meta = {}; cats = {}; n_ep = 0
for f, idxs in keep.items():
    z = np.load(f, allow_pickle=True); m = dict(metas[f])
    out = {}
    for new, old in enumerate(sorted(idxs)):
        for k in ("front", "wrist", "state", "action"):
            out[f"{k}_{new}"] = z[f"{k}_{old}"]
    m["episodes"] = [m["episodes"][old] for old in sorted(idxs)]
    out["meta"] = np.array(json.dumps(m))
    np.savez(os.path.join(a.out, os.path.basename(f)), **out)
    meta[m["task_id"]] = {"suite": suite_of(m["task_id"]), "category": m["category"]}
    cats[m["category"]] = cats.get(m["category"], 0) + len(idxs); n_ep += len(idxs)
json.dump(meta, open(os.path.join(a.out, "task_meta.json"), "w"), indent=1)
suites = {}
for v in meta.values(): suites[v["suite"]] = suites.get(v["suite"], 0) + 1
jerks = [r[2] for r in rows]
print(f"files={len(keep)} episodes={n_ep}/{n_all} cats={cats} suites={suites} jerk中央={np.median(jerks) if jerks else 0:.0f}")

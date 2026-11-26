#!/usr/bin/env python3
"""自己ロールアウト(collect_dpo 出力 npz)のプール群から OFT 学習用 DATA ディレクトリ(symlink + task_meta.json)を作る。
   category は npz meta、suite は tc.json(task_classification)の name 一致(無ければ接尾辞を剥いで再引き)。
   usage: build_fast_data.py --pools pools/pool_self_fast_8191,pools/pool_self_fast_8192 --out pools/data_f5fast --tc kit/work/evalcfg/tc.json"""
import argparse, glob, json, os, re, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--pools", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tc", required=True)
a = ap.parse_args()
tc = json.load(open(a.tc)); name2suite = {t["name"]: s for s, L in tc.items() for t in L}
SUF = re.compile(r"(_table_\d+|_light_\d+|_noise_\d+|_language_\d+.*|_level\d+_sample\d+|_view_\d+_\d+_\d+_\d+_\d+_initstate_\d+)$")
def suite_of(tid):
    if tid in name2suite: return name2suite[tid]
    base = SUF.sub("", tid)
    for s, L in tc.items():
        for t in L:
            if SUF.sub("", t["name"]) == base: return s
    return "unknown"
os.makedirs(a.out, exist_ok=True); meta = {}; n_ep = 0; n_f = 0; cats = {}
for pool in a.pools.split(","):
    for f in sorted(glob.glob(os.path.join(pool, "*.npz"))):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        eps = [e for e in m["episodes"] if e.get("success") and not e.get("collided")]
        if not eps: continue
        dst = os.path.join(a.out, os.path.basename(f))
        if not os.path.exists(dst): os.symlink(os.path.abspath(f), dst)
        meta[m["task_id"]] = {"suite": suite_of(m["task_id"]), "category": m["category"]}
        n_f += 1; n_ep += len(eps); cats[m["category"]] = cats.get(m["category"], 0) + len(eps)
json.dump(meta, open(os.path.join(a.out, "task_meta.json"), "w"), indent=1)
suites = {}
for v in meta.values(): suites[v["suite"]] = suites.get(v["suite"], 0) + 1
print(f"files={n_f} episodes={n_ep} cats={cats} suites={suites}")

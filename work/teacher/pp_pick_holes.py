#!/usr/bin/env python3
"""今の穴(採点の条件の成功が r3gen のどこにも無い T1/T2 の課題。不可能・*_moved を除く)のうち、掴んで置く型の基タスク(hphase の goal が on/in だけ)の課題を書き出す。
usage: pp_pick_holes.py <out.txt> [--per-base N] [--cats ...]"""
import argparse, collections, glob, json, random, re, sys
import numpy as np
sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import base_of_name, stem_for, UNSOLV
from pp_direct import human_plan
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--per-base", type=int, default=0)
ap.add_argument("--cats", default="Robot Initial States,Objects Layout,Sensor Noise,Camera Viewpoints,Background Textures,Light Conditions")
a = ap.parse_args()
P = "/home/katsuki-ono/data/parc/"
cat = {r["name"]: r["category"] for rows in json.load(open("/work/kit/work/evalcfg/tc.json")).values() for r in rows}
ok = set()
for d in glob.glob(P + "r3gen/*_i0"):
    if "90" in d.rsplit("/", 1)[1]:
        continue
    for f in glob.glob(d + "/*.npz"):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        e = m["episodes"][0]
        if e.get("success") and not e.get("collided") and int(e.get("steps") or 999) <= 300:
            ok.add(m["task_id"])
cats = set(a.cats.split(",")); pp_ok = {}; by = collections.defaultdict(list)
for t, c in sorted(cat.items()):
    if c not in cats or t in ok or stem_for(t) in UNSOLV or base_of_name(t).endswith("_moved"):
        continue
    s = stem_for(t)
    if s not in pp_ok:
        pp_ok[s] = human_plan(s)[0] is not None if s else False
    if pp_ok[s]:
        by[base_of_name(t)].append(t)
out = []
for b, ts in sorted(by.items()):
    random.Random(7).shuffle(ts); out += ts[: a.per_base] if a.per_base else ts
open(a.out, "w").write("\n".join(out) + "\n")
print(f"掴んで置く型の穴 {sum(len(v) for v in by.values())}(基タスク {len(by)})→ {len(out)} を {a.out}")
print(collections.Counter(cat[t] for t in out))
print([b[:50] + f" {len(v)}" for b, v in sorted(by.items(), key=lambda x: -len(x[1]))][:20])

#!/usr/bin/env python3
"""10/31 深夜 暗記の手本の長さの点検(r3t1m 48k: 手本 200 step 以上の課題だけ成功 69%、150 未満は 98%)。records/2026-10-30/r3x.md。
r3_select_demos.py と同じ条件・同じ優先で選ぶ手本の長さの分布と、長い(--long 以上)ものに短い別の手本(どの作り手でも)があるかを数える。
  usage: r3_demo_len.py $P <tc.json> --cats "<カテゴリ,…>" [--prefer tplcan_i0] [--long 200]
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import base_of_name  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--cats", required=True); ap.add_argument("--prefer", default="")
ap.add_argument("--skip", default="_smooth_src,evr1gv_i0,evr1gv2_i0,dgte_t2sel,dgte_t1m200")
ap.add_argument("--long", type=int, default=200)
a = ap.parse_args()
G = Path(a.P) / "r3gen"
cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
cats = set(c.strip() for c in a.cats.split(","))
skip = set(a.skip.split(","))
prefer = [x for x in a.prefer.split(",") if x]
cand = collections.defaultdict(list)
for d in sorted(x for x in G.iterdir() if x.is_dir()):
    if d.name in skip or "90" in d.name or d.name.endswith("sel"):
        continue
    for f in d.glob("*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        t = m["task_id"]
        if cat.get(t) not in cats or int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42 or int(e.get("seed", 42)) != 42:
            continue
        if not e.get("success") or e.get("collided"):
            continue
        st = np.asarray(z["state_0"], np.float64)
        if len(st) >= 300 or len(st) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(st[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        tier = prefer.index(d.name) if d.name in prefer else len(prefer) if d.name.startswith("ppds") else len(prefer) + 1
        cand[t].append((tier, ej, len(st), d.name))
sel = {t: min(v) for t, v in cand.items()}
L = np.array([s[2] for s in sel.values()])
print(f"課題 {len(sel)}・選ぶ手本の長さ: <150 {int((L < 150).sum())}・150〜{a.long} {int(((L >= 150) & (L < a.long)).sum())}・{a.long}〜300 {int((L >= a.long).sum())}")
by = collections.Counter(cat[t] for t, s in sel.items() if s[2] >= a.long)
print(f"  長い手本のカテゴリ: {dict(by)}")
alt = []; mk = collections.Counter()
for t, s in sel.items():
    if s[2] < a.long:
        continue
    sh = [c for c in cand[t] if c[2] < a.long]
    if sh:
        b = min(sh, key=lambda c: (c[0], c[1]))
        alt.append((s[2], b[2], s[1], b[1])); mk[b[3]] += 1
if alt:
    A = np.array(alt)
    print(f"  長い {int((L >= a.long).sum())} 課題のうち短い別の手本がある {len(alt)}: 長さ 中央 {np.median(A[:, 0]):.0f} → {np.median(A[:, 1]):.0f}、"
          f"手先 jerk 中央 {np.median(A[:, 2]):.2f} → {np.median(A[:, 3]):.2f}(悪化が 1.5 倍超 {int((A[:, 3] > 1.5 * A[:, 2]).sum())})")
    print(f"  短い別の手本の作り手: {dict(mk.most_common())}")
lb = collections.Counter()
for t, s in sel.items():
    if s[2] >= a.long:
        lb[base_of_name(t)[:60]] += 1
print("  長い手本の多い基タスク:", lb.most_common(14))

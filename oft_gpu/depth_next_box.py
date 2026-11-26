#!/usr/bin/env python3
"""★ 11/01 T3 の深さの 2 周目(box)の課題ごとの init の本数を決める。Mac の PASS=7(work/evalcfg/t3_grid_depth_mac7.tsv)の box 版。
手本の数え方 = 全プール(/work/t3pools の格子・~/data/parc/pool_t3g1101_*、*_black は除く)の npz を課題ごとに数える。目標 TARGET 本(既定 15)。
当たり率 = box の 1 周目(pool_t3g1101_d6{a,b} の summary_*.json)の課題ごとの成功 / 試行(試行の無い課題は全体の率)。
init の本数 = min(ceil(不足 ÷ 当たり率 × 1.2), 40)。Mac が受け持つ課題(--skip、Mac の PASS=7 の一覧)は除く。
  python depth_next_box.py --out /work/kit/work/evalcfg/t3_grid_depth_box2.tsv [--skip /work/kit/work/evalcfg/t3_grid_depth_mac7.tsv]
"""
import argparse, glob, json, math, os
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--skip", default="")
ap.add_argument("--target", type=int, default=15)
ap.add_argument("--cap", type=int, default=40)
a = ap.parse_args()
P = os.path.expanduser("~/data/parc")
pools = [d for d in glob.glob("/work/t3pools/pool_t3g*") + glob.glob("/work/t3pools/pool_t3art*") + glob.glob(f"{P}/pool_t3g1101_*")
         if os.path.isdir(d) and not d.endswith("_black")]
have = Counter()
for d in pools:
    for f in glob.glob(f"{d}/*.npz"):
        have[os.path.basename(f).rsplit("__i", 1)[0]] += 1
rs = [r for d in (f"{P}/pool_t3g1101_d6a", f"{P}/pool_t3g1101_d6b") for f in glob.glob(f"{d}/summary_*.json") for r in json.load(open(f))]
tr = Counter(r["task"] for r in rs); ok = Counter(r["task"] for r in rs if r["ok"])
p_all = sum(ok.values()) / max(sum(tr.values()), 1)
skip = {l.split("\t")[0].strip() for l in open(a.skip) if l.strip() and not l.startswith("#")} if a.skip and os.path.exists(a.skip) else set()
rows = []
for t, n in sorted(have.items()):
    d = a.target - n
    if d <= 0 or t in skip:
        continue
    p = ok[t] / tr[t] if tr[t] else p_all
    if tr[t] and ok[t] == 0:
        continue                                   # 1 周目で 12 回 0 当たり → 同じ先生では取れない(直線の先生へ回す)
    k = min(math.ceil(d / max(p, 0.05) * 1.2), a.cap)
    rows.append((t, k, max(60, 2 * k), d, p))
with open(a.out, "w") as f:
    f.write(f"# 11/01 box の深さ 2 周目: 目標 {a.target} 本に足りない課題。列 = 課題・init の本数・試行の上限(depth_next_box.py)\n")
    for t, k, tries, d, p in rows:
        f.write(f"{t}\t{k}\t{tries}\n")
zero = sorted(t for t in tr if ok[t] == 0 and t not in skip and have[t] < a.target)
with open(a.out.replace(".tsv", "_zero.txt"), "w") as f:
    f.write("\n".join(zero) + ("\n" if zero else ""))
print(f"手本のある課題 {len(have)}・目標 {a.target} 本に足りない {len(rows)} 課題(不足 {sum(r[3] for r in rows)} 本)・init 合計 {sum(r[1] for r in rows)}"
      f"・見込み {sum(min(r[1] * r[4], r[3]) for r in rows):.0f} 本・1 周目 0 当たり {len(zero)} 課題(→ 直線の先生)・全体の当たり {p_all:.0%}")

"""t2 の R1 と均等系の差をタスクごとに、R1 の収集ログのセル成功率(同カテゴリ×同基タスク、別 id)と並べる(10/02)。"""
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
fold = lambda t: re.sub(r"_moved$", "", base_of(t))
rows = json.load(open(R / "work/analysis_1002/collect_rows.json"))
outc = json.load(open(R / "work/analysis_1002/outcomes_all.json"))
cell = defaultdict(lambda: defaultdict(list))
for r in rows:
    who = "R1" if r["hash"] == "dd89c1dd7a27f322" else "pi"
    cell[who][(r["cat"], r["base"])].append(r)
BAL = ["r2main_c9000_t2","r2main_c18000_t2","r2main_c27000_t2","r2main_t2","r2no90_c18000_t2","r2no90_c27000_t2","r2no90_t2","r2no90nohr_c18000_t2","r2r1mix_c18000_t2","r2r1mix_t2"]
t = defaultdict(lambda: defaultdict(lambda: [0, 0]))
cats = {}
for r in outc:
    if r["eval"] in BAL + ["f5rep27000_t2"]:
        x = t[r["task"]][r["eval"]]; x[0] += r["succ"]; x[1] += r["col"]; cats[r["task"]] = r["cat"]
out = []
for task, v in t.items():
    k = (cats[task], fold(task)); c1 = cell["R1"][k]; cp = cell["pi"][k]
    r1o = v["f5rep27000_t2"][0]; bal = np.mean([v[e][0] for e in BAL]); balc = np.mean([v[e][1] for e in BAL])
    out.append((r1o - bal, task, cats[task], r1o, v["f5rep27000_t2"][1], bal, balc,
                4 * np.mean([x["succ"] for x in c1]), 4 * np.mean([x["coll"] for x in c1]), len(c1),
                4 * np.mean([x["succ"] for x in cp]) if cp else float("nan"), len(cp)))
out.sort(key=lambda x: -x[0])
print("差 = R1 実測 − 均等系 10 本の平均(4 ep 中)。R1期待 = 収集ログの同セル成功率 × 4")
print(f"{'差':>5s} {'R1実(衝)':>9s} {'均等(衝)':>10s} {'R1期待(衝)':>11s} {'n':>4s} {'π期待':>6s}  タスク")
for x in out:
    if abs(x[0]) >= 0.9:
        print(f"{x[0]:+5.1f} {x[3]:>5d}({x[4]}) {x[5]:>6.1f}({x[6]:.1f}) {x[7]:>7.1f}({x[8]:.1f}) {x[9]:>4d} {x[10]:>6.1f}  {x[2][:7]} {x[1][:80]}")
tot = sum(x[0] for x in out); print(f"合計差 {tot:+.1f}(R1 107 − 均等系平均 {107 - tot:.1f})")

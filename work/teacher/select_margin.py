# ★ 10/07 余裕を残す先生の手本(work/teacher/v1_margin)から r2tmargin に入れる分を選ぶ:
#   余裕の記録(margin)がある区間が全部 T ≥ 1(掴む前の軌道を障害物へ 8mm ずらしても通る)の手本だけ。基タスクごとに上限 CAP 本
#   (両側の余裕 T + T_away の大きい順、同点は乱数)。選んだ手本へのリンクを work/teacher/v1_margin_sel に置く(build_teacher_sft の入力)
import glob, json, os, random, re, sys, collections
from pathlib import Path
import numpy as np
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
B = lambda t: re.sub(r"(_view_.*|_add_\d+.*|_moved_.*|_level\d+_sample\d+.*|_initstate_.*|_noise_.*|_light_.*|_table_\d+.*|_tb_\d+.*|_lan_.*|_language_.*)$", "", t)
src = Path("work/teacher/v1_margin"); dst = Path("work/teacher/v1_margin_sel")
rows = []
for f in sorted(src.glob("*.npz")):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    mg = m.get("margin") or []
    ok = bool(mg) and all(int(x["T"]) >= 1 for x in mg)
    sc = sum(int(x["T"]) + int(x.get("T_away", 0)) for x in mg)
    rows.append((B(m["task_id"]), f, ok, sc, [x["bias_mm"] for x in mg]))
rng = random.Random(20261007)
by = collections.defaultdict(list)
for r in rows: by[r[0]].append(r)
if dst.exists():
    for x in dst.glob("*.npz"): x.unlink()
dst.mkdir(parents=True, exist_ok=True)
tot = 0
for b, L in sorted(by.items()):
    good = [r for r in L if r[2]]; rng.shuffle(good); good.sort(key=lambda r: -r[3])
    pick = good[:CAP]
    for r in pick: os.symlink(os.path.abspath(r[1]), dst / r[1].name)
    bias = collections.Counter(tuple(r[4]) for r in pick)
    print(f"{len(L):4d} 本 → 余裕 T≥1 {len(good):4d} → 採用 {len(pick):4d}(両側 {sum(r[3] >= 2 * len(r[4]) for r in pick)})  離し幅 {dict(bias.most_common(4))}  {b[:70]}")
    tot += len(pick)
print(f"計 {tot} 本 → {dst}")

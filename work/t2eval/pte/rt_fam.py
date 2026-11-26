#!/usr/bin/env python3
"""★ 11/20 夜 作り直しの再生の結果を家族(課題名の頭)ごとに数える。接触で動かす家族(引き出し・皿を押す・つまみ・電子レンジ)が通るかを見る物差し。
   usage: rt_fam.py <作り直しの名前(シャードの頭)> ...   例 rt_fam.py ctA ctB(ctA0..3 をまとめて 1 列)
          rt_fam.py pick <出力 dir> <手本の dir> <家族ごとの本数>   接触の家族から同数ずつリンクを並べる(試し用)"""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
R = Path("work/t2eval/pte/rt")
FAM = ["open_the_top_drawer_and_put_the_bowl_inside", "push_the_plate_to_the_front_of_the_stove", "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave",
       "open_the_middle_drawer_of_the_cabinet", "turn_on_the_stove", "LIVING_ROOM_SCENE6", "KITCHEN_SCENE3_turn_on_the_stove", "KITCHEN_SCENE8", "KITCHEN_SCENE10", "close_", "open_", "turn_"]


def fam(t):
    for f in FAM:
        if t.startswith(f): return f[:44]
    return "(掴んで置く ほか)"


def meta(f): return json.loads(str(np.load(f, allow_pickle=True)["meta"]))


if sys.argv[1] == "pick":
    D = Path(sys.argv[2]); S = Path(sys.argv[3]); k = int(sys.argv[4]); D.mkdir(parents=True, exist_ok=True); n = {}
    for f in sorted(S.glob("*.npz")):
        fm = fam(meta(f)["task_id"])
        if fm.startswith("(") or n.get(fm, 0) >= k: continue
        n[fm] = n.get(fm, 0) + 1
        if not (D / f.name).exists(): os.symlink(f.resolve(), D / f.name)
    print(f"{sum(n.values())} 本 → {D}: " + " / ".join(f"{a[:28]} {b}" for a, b in n.items())); sys.exit(0)

cols = sys.argv[1:]; T = {}
for c in cols:
    for d in sorted(glob.glob(str(R / (c + "[0-9]")))):
        src = {meta(f)["task_id"]: meta(f) for f in glob.glob(d + "/src/*.npz")}
        for f in glob.glob(d + "/out/*.npz"):
            m = meta(f); e = m["episodes"][0]; s = src.get(m["task_id"], {})
            T.setdefault(fam(m["task_id"]), {}).setdefault(c, []).append((bool(e["success"] and not e["collided"]), bool(e["collided"]), e["steps"], s.get("n0", 0), s.get("ck", 0)))
print("家族".ljust(46) + "".join(f"{c}: 成功/本 (衝突) step 元→新 残した接触".ljust(40) for c in cols))
tot = {c: [0, 0] for c in cols}
for fm in sorted(T):
    line = fm.ljust(46)
    for c in cols:
        v = T[fm].get(c, [])
        if not v: line += "-".ljust(40); continue
        ok = sum(x[0] for x in v); tot[c][0] += ok; tot[c][1] += len(v)
        line += f"{ok}/{len(v)} ({sum(x[1] for x in v)}) {np.median([x[3] for x in v]):.0f}→{np.median([x[2] for x in v]):.0f} 接触 {np.median([x[4] for x in v]):.0f}".ljust(40)
    print(line)
print("合計".ljust(46) + "".join(f"{tot[c][0]}/{tot[c][1]}".ljust(40) for c in cols))

#!/usr/bin/env python3
"""★ 11/21 測定専用: 通しの結果(fxh/<名>_{0,1}.json)を課題の型ごとに数える(型は課題名の言葉から。提出物には入らない)。
   usage: fam_map.py <名> [<名> …] [--tasks]   --tasks で 0/2 の課題名も出す"""
import json, sys, re, collections
from pathlib import Path
S = Path("work/t3lite/fxh")
def fam(t):
    n = t.lower()
    n2 = n.replace("yellow_and_white", "yw").replace("and_place_it", "").replace("and_close_it", "").replace("and_put_it", "")
    two = "_and_" in n2
    if re.match(r"^f_", n): return "什器だけ(開閉・つまみ)"
    if "and_close_it" in n: return "入れて閉める"
    if two or "both" in n: return "2 つ運ぶ・合成"
    if "drawer" in n: return "引き出しの中"
    if "microwave" in n: return "電子レンジ"
    if "stack" in n: return "重ねる"
    if "shelf" in n or "rack" in n: return "棚・ラック"
    if "compartment" in n or "caddy" in n or "book" in n: return "本・仕切り箱"
    if "top_of_the_cabinet" in n or "on_top_of" in n: return "棚の上"
    if "stove" in n: return "コンロの上"
    if "basket" in n or "tray" in n: return "籠・トレイ"
    if "plate" in n or "bowl" in n: return "皿・椀の上"
    return "その他(卓上の位置)"
def stage(r):   # 失敗の本の段(物の記録がある本だけ。什器だけの課題は物が無いので「—」)
    if r.get("collided"): return "衝突"
    if r.get("ee_to_obj_min") is None: return "—"
    if r["ee_to_obj_min"] > 0.05: return "寄れず"
    if (r.get("obj_lift_max") or 0) < 0.03: return "持ち上がらず"
    if (r.get("obj_to_target") or 0) > 0.15: return "運べず"
    return "置けず"
def rows(name):
    out = []
    for f in sorted(S.glob(name + "_?.json")):
        R = json.load(open(f)); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        out += R
    return out
tasks = "--tasks" in sys.argv; names = [a for a in sys.argv[1:] if not a.startswith("--")]
for nm in names:
    R = rows(nm); C = collections.defaultdict(lambda: [0, 0, 0]); T = collections.defaultdict(lambda: [0, 0]); G = collections.defaultdict(collections.Counter)
    for r in R:
        t = r.get("task") or r.get("task_id") or r.get("name"); c = bool(r.get("collided")); s = bool(r.get("done")) and not c
        k = fam(t); C[k][0] += s; C[k][1] += 1; C[k][2] += c; T[(k, t)][0] += s; T[(k, t)][1] += 1
        if not s: G[k][stage(r)] += 1
    print(f"== {nm}: 成功 {sum(v[0] for v in C.values())} / {sum(v[1] for v in C.values())}")
    for k in sorted(C, key=lambda k: -C[k][1]):
        z = [t for (kk, t), v in T.items() if kk == k and v[0] == 0]
        print(f"  {k:22s} {C[k][0]:3d} / {C[k][1]:3d}・全敗の課題 {len(z)} / {len([1 for (kk, t) in T if kk == k])}・失敗の段 " + " ".join(f"{a} {b}" for a, b in G[k].most_common()))
        if tasks:
            for t in z: print("      × " + t[:110])

#!/usr/bin/env python3
"""done にならなかった回を、サーバの記録(dbg)と結果 json から段で分ける(sim は回さない・11/23)。
   段(物の上がり 3cm で分ける): A 寄れない(手と物の原点の最接近 > 12cm)/ B 寄ったが上がらない / E 上がっていないのに終わりまで held(読み違い)/
       C 上げたが done にならず手放した / D 上げて持ったまま 300(終わりの 50 step の 7 割以上で held): D1 置き場の近く(|r1 xy| < 6cm)/ D2 遠い
   usage: stall_tab.py <版> <組_k …> [-v]"""
import json, sys, re
from pathlib import Path
import numpy as np
P = Path("/Users/USER/dev/PARC2026_pre/work/t3lite/fxh"); a = [x for x in sys.argv[1:] if x != "-v"]; V = "-v" in sys.argv; ver = a[0]
tot = {}; rows = []
for sk in a[1:]:
    J = json.load(open(P / f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P / f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    if len(eps) != len(J): print(f"★ {sk}: dbg の回 {len(eps)} と json {len(J)} が合わない → 飛ばす"); continue
    for j, E in zip(J, eps):
        if j["done"]: tot["done"] = tot.get("done", 0) + 1; continue
        held = np.array([bool(r["held"]) for r in E]); r1 = np.array([r["r1"] for r in E]); lf = np.array([r["lf"] for r in E]); g = np.array([r["g"] for r in E]); e = np.array([r["e"] for r in E]); w = np.array([r["w"] for r in E])
        hend = float(held[-50:].mean()); d1 = float(np.hypot(*r1[-1][:2])); lift = j.get("obj_lift_max", 0); near = j.get("ee_to_obj_min", 9)
        if lift >= .03 and hend >= .7: k = "D1 持ったまま置き場の近く" if d1 < .06 else "D2 持ったまま遠い"
        elif lift >= .03: k = "C 上げたが done にならず手放した"
        elif hend >= .7: k = "E 上がっていないのに持っている扱い"
        elif near > .12: k = "A 寄れない(最接近 > 12cm)"
        else: k = "B 寄ったが上がらない"
        tot[k] = tot.get(k, 0) + 1
        h0 = int(np.argmax(held)) if held.any() else -1
        rows.append((k, sk, j["task"][:44], j["ep"], j["steps"], f"最接近 {near * 100:4.1f}cm 上がり {lift * 100:4.1f}cm 終わりの held {hend:.2f} 初めて held t={E[h0]['t'] if h0 >= 0 else '-'} 終わり: |r1 xy| {d1 * 100:4.1f}cm r1 {np.round(r1[-1], 3).tolist()} e_z {e[-1][2]:.3f} lf {lf[-1]:+.1f}(終わり 50 の最小 {lf[-50:].min():+.1f}) g の平均 {g[-50:].mean():+.2f} w {w[-1]:.3f} 物と的 {j.get('obj_to_target', 0) * 100:.1f}cm"))
print(ver, " ".join(a[1:]), "|", " / ".join(f"{k} {v}" for k, v in sorted(tot.items())))
fam = {}
for r in rows: fam.setdefault(r[0], {}).setdefault(re.sub(r"^[A-E]_", "", r[2])[:34], []).append(f"{r[1][0]}{r[1][-1]}e{r[3]}")
for k in sorted(fam): print(" ", k, "|", "; ".join(f"{t} ×{len(v)}" for t, v in sorted(fam[k].items(), key=lambda x: -len(x[1]))))
if V:
    for r in sorted(rows): print("  ", r[0], r[1], r[2], f"ep{r[3]}", r[4], r[5])

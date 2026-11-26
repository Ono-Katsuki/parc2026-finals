#!/usr/bin/env python3
"""★ 11/18 通しのログ(T3_CAMLOG・T3_PLOG)から、視点の網の最初の答えを条件の本当の視点(cond の v{h}_{v}_{s}_{er}_{ev})・部屋と突き合わせる。
   clog の先頭 2 行は起動時の空撃ち(黒い画 → 0 0 0 101 0 0)。usage: cam_e2e_err.py <fxh の名前(例 clf_3)>"""
import json, sys, collections, numpy as np
ok = lambda x: bool(x["done"]) and not x["collided"]; rows = []
for k in (0, 1):
    j = json.load(open(f"work/t3lite/fxh/{sys.argv[1]}_{k}.json")); r = j.get("results", j) if isinstance(j, dict) else j
    P = [json.loads(l) for l in open(f"work/t3lite/fxh/{sys.argv[1]}_{k}.plog")]; C = [l.split() for l in open(f"work/t3lite/fxh/{sys.argv[1]}_{k}.clog")][2:]
    st = [i for i, p in enumerate(P) if p["nrq"] == 0]; assert len(st) == len(r) and len(P) == len(C), (len(st), len(r), len(P), len(C))
    for e, i in zip(r, st):
        tv = [float(x) for x in e["cond"].split("|")[1][1:].split("_")]; c = [float(x) for x in C[i]]
        rows.append((e, [w for w in ("KITCHEN", "LIVING", "STUDY") if w in e["task"]][0], tv, c))
RM = {"KITCHEN": 0, "LIVING": 1, "STUDY": 2}; tab = collections.defaultdict(collections.Counter)
for e, room, tv, c in rows:
    dh = abs((c[1] - tv[0] + 180) % 360 - 180); bad = []
    if int(c[0]) != RM[room]: bad.append("部屋")
    if dh > 10: bad.append("回転")
    if abs(c[2] - tv[1]) > 5: bad.append("上下")
    if abs(c[3] - tv[2]) > 8: bad.append("距離")
    st_ = "成功" if ok(e) else "衝突" if e["collided"] else "寄れず" if e["ee_to_obj_min"] > 0.05 else "他"
    tab["視点の網 外れ(" + "・".join(bad) + ")" if bad else "視点の網 合い"][st_] += 1; tab["計"][st_] += 1
    if bad and "-v" in sys.argv: print(room, "本当", tv, "網", c, st_, round(e["ee_to_obj_min"], 2))
for k, v in sorted(tab.items()): print(k, dict(v), sum(v.values()))

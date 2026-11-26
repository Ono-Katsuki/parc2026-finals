#!/usr/bin/env python3
"""着地の直し(zq・zwh など)と基準で、公式の成功・厳しい成功が入れ替わった回を、段差(掴んだ高さ − 置き場の見当)と並べる(11/23・記録だけ)。
   usage: zp_flip.py <基準の版> <直しの版> <組_k …>"""
import json, sys, importlib.util
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = sys.argv[1:]; TH = .001
def strict(r):
    ser = dict(r.get("oser", {})); ser.update(r["ser"]); mx = {n: max(v) for n, v in ser.items() if v}
    man = {n for n, v in mx.items() if v > 0.05 and n in r["ooi"]}; oth = {n: v for n, v in mx.items() if n not in man and v > TH}
    return bool(r["done"] and not r["collided"]), bool(r["done"] and not r["collided"] and not oth), (max(oth.values()) * 1000 if oth else 0.0)
def dz(ver, sk):
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    out = []
    for E in eps:
        pre = None; v = None
        for d in E:
            if not d["held"] and d["w"] > .03: pre = d
            elif d["held"] and pre is not None:
                v = (pre["e"][2] + pre["r0"][2] - (d["e"][2] + d["r1"][2])) * 100; break
        out.append(v)
    return out
bands = {}
for sk in a[2:]:
    A = [json.loads(l) for l in open(P + f"rp_{a[0]}_{sk}.jsonl")]; B = [json.loads(l) for l in open(P + f"rp_{a[1]}_{sk}.jsonl")]; D = dz(a[0], sk)
    for i, (x, y) in enumerate(zip(A, B)):
        ox, sx, mx = strict(x); oy, sy, my = strict(y); d = D[i] if i < len(D) else None
        k = "—" if d is None else "≤3.5" if d <= 3.5 else "3.5〜4.5" if d <= 4.5 else "4.5〜9" if d <= 9 else "9 超"
        b = bands.setdefault(k, [0, 0, 0, 0, 0, 0, 0]); b[0] += 1; b[1] += ox; b[2] += oy; b[3] += sx; b[4] += sy; b[5] += (x["steps"] != y["steps"])
        if x["done"] and y["done"]: b[6] += y["steps"] - x["steps"]
        if ox != oy or sx != sy: print(f"  {sk} ep{i:2d} {x['task'][:46]:46s} 段差 {d if d is None else round(d, 1)} | 基準 {'公○' if ox else '公×'}{'厳○' if sx else '厳×'} {x['steps']} 他 {mx:.1f} → {'公○' if oy else '公×'}{'厳○' if sy else '厳×'} {y['steps']} 他 {my:.1f}")
print("段差[cm]の帯: 本数 / 公式 基準 → 直し / 厳しい 基準 → 直し / step が違う本数 / 両方 done の step 差の合計")
for k in ("≤3.5", "3.5〜4.5", "4.5〜9", "9 超", "—"):
    if k in bands: b = bands[k]; print(f"  {k:8s} {b[0]:3d} 本 | 公式 {b[1]} → {b[2]} | 厳しい {b[3]} → {b[4]} | step 違い {b[5]} | step 差 {b[6]:+d}")

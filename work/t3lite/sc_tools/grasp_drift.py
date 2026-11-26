#!/usr/bin/env python3
"""降りる間に、物の読み(世界の座標 = 手 + r0)がどれだけ流れるか、と掴みの結果。物は掴む前は動かない → 流れ = 読みの誤差の変化。
   usage: grasp_drift.py [-v] <版> <組_k…>"""
import json, sys, numpy as np
V = "-v" in sys.argv; A = [a for a in sys.argv[1:] if a != "-v"]; nm = A[0]; D = "work/t3lite/fxh/"; ROW = []
for s in A[1:]:
    R = [json.loads(l) for l in open(f"{D}rp_{nm}_{s}.jsonl")]; E = []
    for l in (json.loads(x) for x in open(f"{D}rq_{nm}_{s}.dbg.jsonl")):
        if not E or l["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(l)
    if len(E) != len(R): print(s, "回の数が合わない", len(E), len(R)); continue
    for i, (ep, r) in enumerate(zip(E, R)):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw); by = {l["t"] - 1: l for l in ep if l["nrq"] == 0}
        c0 = next((t for t in range(1, n) if gw[t] < gw[t - 1] - 5e-4 and gw[:t].max() > .036), None)
        if c0 is None or c0 < 30 or c0 not in by: continue
        c1 = next((t for t in range(c0, n - 1) if abs(gw[t + 1] - gw[t]) < 1e-4), min(c0 + 8, n - 1))
        err = {t: (np.asarray(by[t]["e"]) + np.asarray(by[t]["r0"]) - op[t]) * 1000 for t in range(c0 - 28, c0 + 1) if t in by}
        a = [err[t] for t in range(c0 - 28, c0 - 14) if t in err]; b = [err[t] for t in range(c0 - 3, c0 + 1) if t in err]
        if len(a) < 5 or len(b) < 2: continue
        a, b = np.median(a, 0), np.median(b, 0); dr = b - a; hz = float(by[c0]["e"][2] - op[c0, 2]) * 1000; r0c = float(np.linalg.norm(by[c0]["r0"][:2])) * 1000
        if np.linalg.norm(op[c0, :2] - np.asarray(by[c0]["e"][:2])) > .12: continue   # 物から離れた所の空閉じは別の話
        push = float(np.linalg.norm(op[c1, :2] - op[c0, :2])) * 1000; lift = float(op[c0:c0 + 45, 2].max() - op[c0, 2]) * 1000
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = max([1000 * max(v[c0:c1 + 10] or [0]) - 1000 * v[max(c0 - 1, 0)] for v in ser.values() if len(v) > c0] or [0])
        ok = r["done"] and not r["collided"]; ROW.append((s, i, r["task"], ok, r["done"], r["steps"], dr, a, b, r0c, push, lift, sup, hz))
        if V: print(f"{s} ep{i:2d} {r['task'][:34]:34s} {'ok ' if ok else ('衝d' if r['done'] else '-- ')}{r['steps']:3d} 閉じ t{c0} 早い読み−物 {a[0]:+5.0f},{a[1]:+5.0f} 閉じ前 {b[0]:+5.0f},{b[1]:+5.0f} 流れ {np.linalg.norm(dr[:2]):4.1f}mm |r0| {r0c:4.0f} 押し {push:4.1f} 持ち上がり {lift:4.0f} 支え +{sup:.1f}")
print("\n数えた回", len(ROW))
for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 99)):
    q = [x for x in ROW if lo <= np.linalg.norm(x[6][:2]) < hi]
    if q: print(f"  流れ {lo}〜{hi}mm: {len(q):3d} 本 | 持ち上がった(>3cm) {sum(x[11] > 30 for x in q):3d} | 成功 {sum(x[3] for x in q):3d} | 押しの中央 {np.median([x[10] for x in q]):.1f}mm | 押し ≥2.5mm {sum(x[10] >= 2.5 for x in q)}")

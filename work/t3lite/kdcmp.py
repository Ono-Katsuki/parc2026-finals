#!/usr/bin/env python3
"""★ 11/20 掴み方の値 kd(種類の網)と向き yth が、摂動なし A と全重ね B でどれだけ違うかを 1 本ずつ(測定専用)。入力: fxh/<名>_{0,1}.glog と .json。usage: kdcmp.py <A> <B>"""
import json, sys, numpy as np
S = "work/t3lite/fxh"
def load(n):
    d = {}
    for k in (0, 1):
        rows = [r for r in json.load(open(f"{S}/{n}_{k}.json")) if isinstance(r, dict) and "task" in r]
        g = [j for j in map(json.loads, open(f"{S}/{n}_{k}.glog")) if j["nrq"] == 0][-len(rows):]
        if len(g) != len(rows): print(f"★ {n}_{k}: glog {len(g)} vs 結果 {len(rows)}"); continue
        for r, j in zip(rows, g): d[(r["task"], str(r["ep"]))] = (r, j)
    return d
A, B = load(sys.argv[1]), load(sys.argv[2]); ok = lambda r: r["done"] and not r["collided"]; n = dict(h=0, f=0, r=0, rr=0, rh=0, y=0, any=0); N = 0
for k in sorted(A):
    if k not in B or A[k][1]["kd"] is None or B[k][1]["kd"] is None: continue
    a, b = np.array(A[k][1]["kd"]), np.array(B[k][1]["kd"]); ya, yb = A[k][1]["yth"] or 0, B[k][1]["yth"] or 0; N += 1; t = []
    if abs(a[0] - b[0]) > .015: t.append(f"高さ {a[0]*100:+.1f}→{b[0]*100:+.1f}cm"); n["h"] += 1
    fl = [nm for i, nm in ((1, "本"), (2, "モカ"), (3, "柄")) if (a[i] > 0) != (b[i] > 0)]
    if fl: t.append("旗 " + "/".join(f"{nm}{'消' if a[i] > 0 else '立'}" for i, nm in ((1, "本"), (2, "モカ"), (3, "柄")) if (a[i] > 0) != (b[i] > 0))); n["f"] += 1
    if (a[4] > 0) != (b[4] > 0): t.append(f"縁 {'消' if a[4] > 0 else '立'}"); n["r"] += 1
    elif a[4] > 0:
        if abs(a[5] - b[5]) > .008: t.append(f"縁半径 {a[5]*100:.1f}→{b[5]*100:.1f}"); n["rr"] += 1
        if abs(a[6] - b[6]) > .01: t.append(f"縁高さ {a[6]*100:.1f}→{b[6]*100:.1f}"); n["rh"] += 1
    dy = abs((ya - yb + 90) % 180 - 90)
    if dy > 15: t.append(f"向き {ya:+.0f}→{yb:+.0f}"); n["y"] += 1
    if t: n["any"] += 1; print(f"{k[0][:60]:60s} ep{k[1]} {'○' if ok(A[k][0]) else '×'}→{'○' if ok(B[k][0]) else '×'} " + " | ".join(t))
print(N, "本:", n)

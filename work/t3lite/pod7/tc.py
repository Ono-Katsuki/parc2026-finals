#!/usr/bin/env python3
"""★ 11/20 通しの記録 xlog の時間の流れを A・B で並べる(測定専用)。usage: tc.py <A 名> <B 名> <課題名の一部> <ep> [置き場]
   列: t / A: |r0| 水平・高さ, |見当−手| 水平, 指令 g, 持ち(x[39]), 開き(x[37]) / B: 同じ"""
import json, sys, numpy as np
A_, B_, key, ep = sys.argv[1:5]; D = sys.argv[5] if len(sys.argv) > 5 else "work/t3lite/pod7/out"
def load(n):
    d = {}
    for k in (0, 1):
        rows = [r for r in json.load(open(f"{D}/{n}_{k}.json")) if isinstance(r, dict) and "task" in r]; sg, cur = [], []
        for l in open(f"{D}/{n}_{k}.xlog"):
            j = json.loads(l)
            if "reset" in j:
                if cur: sg.append(cur); cur = []
            elif "x" in j: cur.append(j)
        if cur: sg.append(cur)
        for r, s in zip(rows, sg): d[(r["task"], str(r["ep"]))] = (r, s)
    return d
A, B = load(A_), load(B_)
for k in sorted(A):
    if key not in k[0] or k[1] != ep or k not in B: continue
    print(k, "A", {q: A[k][0][q] for q in ("done", "collided", "steps")}, "B", {q: B[k][0][q] for q in ("done", "collided", "steps")})
    f = lambda j: (lambda x: f"r0 {np.hypot(x[8], x[9])*100:5.1f} z{x[10]*100:+6.1f} 見当 {np.hypot(x[23], x[24])*100:5.1f} z{x[25]*100:+6.1f} 置 {np.hypot(x[26], x[27])*100:5.1f} g {j['g']:+.2f} 持 {x[39]:.0f} 開 {x[37]:.0f} w {x[31]:+.2f}")(np.asarray(j["x"]))
    for t in list(range(0, 12, 2)) + list(range(12, 300, 12)):
        a = f(A[k][1][t]) if t < len(A[k][1]) else ""; b = f(B[k][1][t]) if t < len(B[k][1]) else ""
        if a or b: print(f"{t:3d} | {a:74s} | {b}")

#!/usr/bin/env python
"""★ 11/20 通しの記録 xlog の頭の入力 x を、同じ本の 2 走(例: 摂動なし と 全重ね)で比べる(測定専用)。
usage: xcmp.py <A 名前> <B 名前> [t]   例: xcmp.py qft23b_ccl qft23b_c951 1
A で成功・B で失敗の本について、t step 目の x の差が大きい次元を出す。"""
import json, sys, numpy as np
S = "work/t3lite"
def segs(n, k):
    out, cur = [], []
    for l in open(f"{S}/xl/{n}_{k}.xlog"):
        d = json.loads(l)
        if "reset" in d:
            if cur: out.append(cur); cur = []
        elif "x" in d: cur.append(d)
    if cur: out.append(cur)
    return out
def load(n):
    d = {}
    for k in (0, 1):
        rows = [r for r in json.load(open(f"{S}/fxh/{n}_{k}.json")) if isinstance(r, dict) and "task" in r]
        sg = segs(n, k)
        if len(sg) != len(rows): print(f"★ {n}_{k}: 区切り {len(sg)} 本 vs 結果 {len(rows)} 本"); continue
        for r, s in zip(rows, sg): d[(r["task"], r["ep"])] = (r, s)
    return d
if __name__ == "__main__":
    A, B = load(sys.argv[1]), load(sys.argv[2]); t = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    ok = lambda r: r["done"] and not r["collided"]
    tot = np.zeros(40); n = 0
    for k in sorted(A):
        if k not in B or not ok(A[k][0]) or ok(B[k][0]): continue
        xa = np.asarray(A[k][1][min(t, len(A[k][1])) - 1]["x"]); xb = np.asarray(B[k][1][min(t, len(B[k][1])) - 1]["x"])
        d = np.abs(xa - xb); tot += d > 0.03; n += 1
        big = [f"{i}:{xa[i]:+.2f}→{xb[i]:+.2f}" for i in np.argsort(-d)[:8] if d[i] > 0.03]
        print(k[0][:58].ljust(58), k[1], "最接近", round(B[k][0].get("ee_to_obj_min", 9) * 100, 1), " ".join(big))
    print("差 0.03 超の本数(次元ごと)/", n, ":", {i: int(v) for i, v in enumerate(tot) if v})

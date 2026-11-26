#!/usr/bin/env python3
"""★ 11/20 補正器の読み(頭の入力 r0 = 物 − 手)と掴む点の見当が、摂動なし A と全重ね B でどれだけ違うか(t=0、手の位置は同じ)を全部の本で並べ、結末との関係を見る(測定専用)。
   usage: rz.py <A 名> <B 名> [置き場]"""
import json, sys, numpy as np
A_, B_ = sys.argv[1:3]; D = sys.argv[3] if len(sys.argv) > 3 else "work/t3lite/pod7/out"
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
A, B = load(A_), load(B_); ok = lambda r: r["done"] and not r["collided"]; R = []
for k in sorted(A):
    if k not in B: continue
    xa, xb = np.asarray(A[k][1][0]["x"]), np.asarray(B[k][1][0]["x"]); d = (xb - xa) * 100
    R.append((k, ok(A[k][0]), ok(B[k][0]), np.hypot(d[8], d[9]), d[10], np.hypot(d[23], d[24]), d[25], np.hypot(d[26], d[27]), d[28], np.hypot(d[11], d[12]), d[13]))
def show(name, rs):
    if not rs: return
    a = np.array([r[3:] for r in rs]); print(f"{name} {len(rs)} 本: 補正器 物 水平 中央 {np.median(a[:,0]):.1f} / 高さ 中央 {np.median(a[:,1]):+.1f} 絶対値の中央 {np.median(np.abs(a[:,1])):.1f} 2cm 超 {int((np.abs(a[:,1])>2).sum())} | 見当 水平 {np.median(a[:,2]):.1f} 高さ {np.median(np.abs(a[:,3])):.1f} | 置く見当 水平 {np.median(a[:,4]):.1f} | 補正器 置 水平 {np.median(a[:,6]):.1f} 高さ {np.median(np.abs(a[:,7])):.1f}")
show("両方成功", [r for r in R if r[1] and r[2]]); show("A 成功 B 失敗", [r for r in R if r[1] and not r[2]]); show("両方失敗", [r for r in R if not r[1] and not r[2]]); show("A 失敗 B 成功", [r for r in R if not r[1] and r[2]])
if len(sys.argv) > 4:
    for r in R: print(f"{r[0][0][:60]:60s} ep{r[0][1]} {'○' if r[1] else '×'}→{'○' if r[2] else '×'} 補正器 物 {r[3]:4.1f} z{r[4]:+5.1f} 見当 {r[5]:4.1f} z{r[6]:+5.1f} 置見当 {r[7]:4.1f} z{r[8]:+5.1f} 補正器 置 {r[9]:4.1f} z{r[10]:+5.1f}")

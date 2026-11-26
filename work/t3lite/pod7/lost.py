#!/usr/bin/env python3
"""★ 11/20 Pod の通し 2 走(A = 摂動なし、B = 全重ね)で A 成功・B 失敗の本を 1 本ずつ: 段・最初の点のずれ(B − A、cm)・補正器の読みのずれ・縁の値(測定専用)。
   頭の入力 x の並び(policy_server.py): 8-10 r0(補正器が読んだ 物 − 手)・11-13 r1(置き先 − 手)・23-25 掴む点の見当 − 手・26-28 置く点の見当 − 手・35,36 縁の半径/高さ。
   手の初期位置は A と B で同じ(cond は背景/照明・視点・ノイズだけ)なので差はそのまま読みの差。
   usage: lost.py <A 名> <B 名> [置き場(既定 work/t3lite/pod7/out)]"""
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
        if len(sg) != len(rows): print(f"★ {n}_{k}: 区切り {len(sg)} vs 結果 {len(rows)}"); continue
        for r, s in zip(rows, sg): d[(r["task"], r["ep"])] = (r, s)
    return d
A, B = load(A_), load(B_); ok = lambda r: r["done"] and not r["collided"]; cnt = {}
def stage(r):
    if r["done"]: return "置けたが衝突" if r["collided"] else "成功"
    if r["ee_to_obj_min"] > 0.05: return "寄れず"
    if r["obj_lift_max"] < 0.05: return "掴めず"
    return "置けず" + ("(衝突)" if r["collided"] else "")
T = 3   # 最初の点が入った後の 3 step 目
for k in sorted(A):
    if k not in B or not ok(A[k][0]) or ok(B[k][0]): continue
    xa = np.asarray(A[k][1][T]["x"]); xb = np.asarray(B[k][1][T]["x"]); r = B[k][0]; s = stage(r); cnt[s] = cnt.get(s, 0) + 1
    c = lambda a, b: np.linalg.norm((xb - xa)[a:b]) * 100
    print(f"{k[0][:62]:62s} ep{k[1]} {s:8s} 最接近 {r['ee_to_obj_min']*100:4.1f} 持上 {r['obj_lift_max']*100:4.1f} | 掴む点 水平 {c(23,25):4.1f} 高さ {(xb-xa)[25]*100:+5.1f} | 置く点 水平 {c(26,28):4.1f} 高さ {(xb-xa)[28]*100:+5.1f} | 補正器 物 {c(8,11):4.1f} 置 {c(11,14):4.1f} | 縁 {xa[35]:.2f},{xa[36]:.2f} → {xb[35]:.2f},{xb[36]:.2f}")
print(cnt)

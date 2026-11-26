#!/usr/bin/env python3
"""★ 11/20 置く点: 全重ねで視点が動いたとき、Qwen の答えは本当の画素の動きについて行っているか。
   同じ課題・同じ試行の 摂動なし(A)と 全重ね(B)で、本当の置き場の画素の動き d_true = true_B − true_A と、答えの動き d_ans = ans_B − ans_A を比べる。
   d_ans ≈ d_true ならついて行っている。d_ans ≈ 0 なら「課題ごとに覚えた場所」を答えている。usage: plshift.py <A> <B> [pick]"""
import json, re, sys, glob, numpy as np
A, B = sys.argv[1:3]; key = "obj" if sys.argv[3:4] == ["pick"] else "tgt"; D = "work/t3lite/pod7/out"


def load(n):
    R = {}
    for k in (0, 1):
        rows = json.load(open(f"{D}/{n}_{k}.json")); rows = rows if isinstance(rows, list) else rows.get("rows", rows.get("episodes"))
        ans = [json.loads(l) for l in open(f"{D}/{n}_{k}.xlog.ans")]; ans = [a for a in ans if not a["req"]][-len(rows):]
        for r, a in zip(rows, ans):
            f = glob.glob(f"{D}/{n}_{k}_gt/{r['task']}_ep{r['ep']}.npz"); 
            if not f: continue
            m = json.loads(str(np.load(f[0], allow_pickle=True)["meta"])); P = m["pix_rowcol"]
            g = re.search(rf'"{"pick" if key == "obj" else "place"}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)', a["ans0" if key == "obj" else "ans"] or "")
            if key not in P or not g: continue
            R[(r["task"], r["ep"])] = (np.array(P[key][:2], float), np.array([float(g.group(2)) / 1000 * 128, 127 - float(g.group(1)) / 1000 * 128]), bool(r["done"] and not r["collided"]), r.get("cond", ""))
    return R


a = load(A); b = load(B); K = sorted(set(a) & set(b)); dt = np.array([b[k][0] - a[k][0] for k in K]); da = np.array([b[k][1] - a[k][1] for k in K]); eb = np.array([np.linalg.norm(b[k][1] - b[k][0]) for k in K]); ea = np.array([np.linalg.norm(a[k][1] - a[k][0]) for k in K])
mv = np.linalg.norm(dt, axis=1)
print(f"{key}: {len(K)} 本 | 本当の画素の動き 中央 {np.median(mv):.1f}px | 答えの外れ A 中央 {np.median(ea):.1f}px・B 中央 {np.median(eb):.1f}px")
for lo, hi in ((0, 3), (3, 8), (8, 16), (16, 999)):
    s = (mv >= lo) & (mv < hi)
    if s.sum() == 0: continue
    # ついて行った割合 = d_ans の d_true 方向への射影 / |d_true|
    fr = [(da[i] @ dt[i]) / (mv[i] ** 2) for i in np.where(s)[0] if mv[i] > 1e-6]
    print(f"  本当の動き {lo}〜{hi}px: {int(s.sum()):2d} 本 | B の外れ 中央 {np.median(eb[s]):.1f}px・6px 超 {int((eb[s] > 6).sum())} | ついて行った割合 中央 {np.median(fr) if fr else float('nan'):.2f} | B の成功 {sum(b[K[i]][2] for i in np.where(s)[0])}/{int(s.sum())}")
if len(sys.argv) > 4:
    for i in np.argsort(-eb)[:14]: print(f"    {K[i][0][:58]:58s} ep{K[i][1]} 外れ {eb[i]:4.1f}px 本当の動き ({dt[i][0]:+5.1f},{dt[i][1]:+5.1f}) 答えの動き ({da[i][0]:+5.1f},{da[i][1]:+5.1f}) {b[K[i]][3][-28:]}")

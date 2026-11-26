#!/usr/bin/env python3
"""掴む点の見当の外れと置き場の見当の外れが同じ向きか(11/23・通しの json + dbg だけ。sim は回さない)。
   dp = 最初の掴む点の見当 − 本当の物(obj0)、dq = 最初の置き場の見当 − 本当の置き場(tgt0。領域は中心)。水平だけ。
   案: 置き場の見当から「掴む点の直し(初めて閉じるときの 手 + r0 − 最初の見当)」を引く。
   usage: pp_corr.py <版> <組_k …> [-v]"""
import json, sys, numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; R = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for j, E in zip(J, eps):
        if j.get("tgt0") is None or j.get("obj0") is None: continue
        d0 = next((d for d in E if d.get("prior") is not None), None)
        if d0 is None: continue
        pr = np.array(d0["prior"], float); o = np.array(j["obj0"][:2]); t = np.array(j["tgt0"][:2])
        dp = pr[:2] - o; dq = pr[3:5] - t
        c = next((d for d in E if d["g"] > 0), None)
        fx = (np.array(c["e"][:2]) + np.array(c["r0"][:2]) - pr[:2]) if c is not None else None   # 補正器が掴む点へ入れた直し(初めて閉じるとき)
        q1 = (np.array(c["e"][:2]) + np.array(c["r1"][:2]) - t) if c is not None else dq          # そのときサーバが使っている置き場の見当の外れ
        R.append((sk, j["task"][:48], j["ep"], bool(j["done"] and not j["collided"]), dp, dq, fx, q1, float(j.get("obj_lift_max") or 0)))
n = len(R); DP = np.array([r[4] for r in R]) * 100; DQ = np.array([r[5] for r in R]) * 100
print(f"{ver}: {n} 本 | 掴む点の見当の外れ 中央 {np.median(np.hypot(*DP.T)):.1f}cm・置き場の見当の外れ 中央 {np.median(np.hypot(*DQ.T)):.1f}cm")
for nm, m in (("全部", np.ones(n, bool)), ("置き場の外れ 6cm 超", np.hypot(*DQ.T) > 6), ("掴む点の外れ 3cm 超", np.hypot(*DP.T) > 3)):
    if m.sum() < 3: continue
    cx = np.corrcoef(DP[m, 0], DQ[m, 0])[0, 1]; cy = np.corrcoef(DP[m, 1], DQ[m, 1])[0, 1]
    print(f"  {nm} {int(m.sum())} 本: 相関 x {cx:+.2f} y {cy:+.2f} | 置き場の外れ 中央 {np.median(np.hypot(*DQ[m].T)):.1f} → 本当の掴む点の外れを引くと {np.median(np.hypot(*(DQ[m] - DP[m]).T)):.1f}cm")
M = [r for r in R if r[6] is not None]; Q1 = np.array([r[7] for r in M]) * 100; FX = np.array([r[6] for r in M]) * 100
print(f"  閉じた回 {len(M)} 本: 使っている置き場の外れ 中央 {np.median(np.hypot(*Q1.T)):.1f}cm・6cm 超 {int((np.hypot(*Q1.T) > 6).sum())} 本 → 補正器の直しを足すと 中央 {np.median(np.hypot(*(Q1 + FX).T)):.1f}cm・6cm 超 {int((np.hypot(*(Q1 + FX).T) > 6).sum())} 本")
if V:
    for r in R:
        if np.hypot(*r[5]) * 100 > 6 or (r[6] is not None and np.hypot(*r[6]) * 100 > 3):
            fx = r[6] * 100 if r[6] is not None else np.array([np.nan, np.nan]); q1 = r[7] * 100
            print(f"   {r[0]} {r[1]:48s} ep{r[2]} {'成' if r[3] else '－'} 上{r[8] * 100:3.0f} | 掴む点の外れ {r[4][0] * 100:+5.1f} {r[4][1] * 100:+5.1f} | 補正器の直し {fx[0]:+5.1f} {fx[1]:+5.1f} | 置き場の外れ {q1[0]:+5.1f} {q1[1]:+5.1f} → 足すと {q1[0] + fx[0]:+5.1f} {q1[1] + fx[1]:+5.1f}")

#!/usr/bin/env python3
"""縁つまみで運ぶ間に指幅が掛け金の下限(HLAT .0015)を割って落とす回を数える(11/23・dbg だけ読む)。
   出す数: (1) 持っている(held・w<.03)間の指幅の最小の分布 (2) 持ちが w ≤ HLAT で外れた回(運びの途中 = 手が掴んだ高さから 3cm 超) (3) 空で閉じ切ったときの指幅(g>0 が 8 step 続き・held でない)
   usage: hlat_tab.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]
mins = []; drops = []; empty = []; n = 0
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    for i, E in enumerate(eps):
        j = J[i] if i < len(J) else {}; n += 1; zg = None; run = 0; mn = None; gp = 0
        for k, d in enumerate(E):
            w = d["w"]; gp = gp + 1 if d["g"] > 0 else 0
            if d["held"] and w < .03:
                if zg is None: zg = d["e"][2]; mn = w
                mn = min(mn, w); run += 1
            else:
                if zg is not None:
                    up = E[k - 1]["e"][2] - zg > .03
                    if run >= 5: mins.append((mn, sk, j.get("task", "?")[:50], j.get("ep"), bool(j.get("done")), j.get("steps")))
                    if run >= 5 and w <= .0016 and E[k - 1]["g"] > 0: drops.append((sk, j.get("task", "?")[:50], j.get("ep"), d["t"], w * 1000, up, bool(j.get("done")), j.get("steps")))
                zg = None; run = 0
                if gp >= 8 and w < .003: empty.append(w)
        if zg is not None and run >= 5: mins.append((mn, sk, j.get("task", "?")[:50], j.get("ep"), bool(j.get("done")), j.get("steps")))
m = np.array([x[0] for x in mins]) * 1000; e = np.array(empty) * 1000
print(f"{ver}: {n} 本 | 持ちの区間 {len(m)} | 指幅の最小[mm] の分布: <1.6 {int((m < 1.6).sum())}・1.6–1.8 {int(((m >= 1.6) & (m < 1.8)).sum())}・1.8–2.0 {int(((m >= 1.8) & (m < 2.0)).sum())}・2.0–2.5 {int(((m >= 2.0) & (m < 2.5)).sum())}・2.5–5 {int(((m >= 2.5) & (m < 5)).sum())}・5–30 {int((m >= 5).sum())}")
print(f"  下限を割って持ちが外れた {len(drops)} 回(うち運びの途中 {sum(1 for d in drops if d[5])})")
if len(e): print(f"  空で閉じ切った指幅[mm]: {len(e)} step・中央 {np.median(e):.2f}・90% {np.percentile(e, 90):.2f}・最大 {e.max():.2f}・1.0 超 {int((e > 1.0).sum())}・0.5 超 {int((e > 0.5).sum())}")
if V:
    for d in drops: print("   外れ", d[0], d[1], f"ep{d[2]} t={d[3]} w={d[4]:.2f}mm", "運び" if d[5] else "低い", "done" if d[6] else "----", d[7])
    for x in sorted(mins)[:14]: print("   最小", f"{x[0] * 1000:.2f}mm", *x[1:4], "done" if x[4] else "----", x[5])

#!/usr/bin/env python3
"""離しの揺れ: 閉じ ≥ 30 step のあとの最初の「開く」から N step 以内にまた「閉じる」が出た回を数え、結果と step を並べる。 usage: flick.py <版> <組_k…> [-v]"""
import sys, json, numpy as np
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; T = []
for s in A:
    R = json.load(open(f"work/t3lite/fxh/rq_{V}_{s}.json")); R = R["episodes"] if isinstance(R, dict) and "episodes" in R else R
    E = []; cur = []
    for l in open(f"work/t3lite/fxh/rq_{V}_{s}.dbg.jsonl"):
        d = json.loads(l)
        if cur and d["t"] <= cur[-1]["t"] and d["nrq"] == 0: E.append(cur); cur = []
        cur.append(d)
    if cur: E.append(cur)
    assert len(E) == len(R), (s, len(E), len(R))
    for e, r in zip(E, R):
        g = [d["g"] for d in e]; run = 0; rel = None
        for i, x in enumerate(g):
            if x > 0: run += 1
            else:
                if run >= 30: rel = i; break
                run = 0
        if rel is None: T.append((s, r["task"][:50], bool(r.get("success")), len(e), None, None, None)); continue
        re = next((i for i in range(rel + 1, min(rel + 5, len(g))) if g[i] > 0), None)
        hold = 0
        if re is not None:
            j = re
            while j < len(g) and g[j] > 0: j += 1; hold += 1
        d = e[rel]; T.append((s, r["task"][:50], bool(r.get("success")), len(e), rel, re, hold, e[rel]["w"], bool(r.get("collided")), bool(r.get("done"))))
print(V, "回", len(T), "| 離しまで行った回", sum(t[4] is not None for t in T))
fl = [t for t in T if t[4] is not None and t[5] is not None]; nf = [t for t in T if t[4] is not None and t[5] is None]
print(f"離して 4 step 以内にまた閉じた回 {len(fl)}: 成功 {sum(t[2] for t in fl)}・失敗 {sum(not t[2] for t in fl)} | 揺れなし {len(nf)}: 成功 {sum(t[2] for t in nf)}・失敗 {sum(not t[2] for t in nf)}")
print("  揺れた回の「また閉じた」の続いた step:", sorted(t[6] for t in fl))
print("  揺れた回の離した時の指幅 w(mm):", sorted(round(t[7] * 1000, 1) for t in fl))
print("  揺れなしの離した時の指幅 w(mm) 分布: <5 が %d・5〜30 が %d・≥30 が %d" % (sum(t[7] < .005 for t in nf), sum(.005 <= t[7] < .03 for t in nf), sum(t[7] >= .03 for t in nf)))
if VB:
    for t in fl: print("   ", t[0], t[1], "ok" if t[2] else ("衝d" if t[9] else "--"), t[3], "離", t[4], "再閉", t[5], "続", t[6], "w %.1f" % (t[7] * 1000))

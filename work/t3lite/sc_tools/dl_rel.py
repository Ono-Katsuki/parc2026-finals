#!/usr/bin/env python3
"""通しの dbg 記録から: 離した(閉じ ≥ 30 step のあと開く指令)あと、環境の done が何 step 後に来るか・その間の「終わり」の値 dl(門をかけた後)を並べる。 usage: dl_rel.py <版> <組_k…> [-v]"""
import sys, json, numpy as np
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; ALL = []
for s in A:
    R = json.load(open(f"work/t3lite/fxh/rq_{V}_{s}.json")); R = R["episodes"] if isinstance(R, dict) and "episodes" in R else R
    E = []; cur = []
    for l in open(f"work/t3lite/fxh/rq_{V}_{s}.dbg.jsonl"):
        d = json.loads(l)
        if cur and d["t"] <= cur[-1]["t"] and d["nrq"] == 0: E.append(cur); cur = []
        cur.append(d)
    if cur: E.append(cur)
    if len(E) != len(R): print("★ 回の数が合わない", s, len(E), len(R)); continue
    for e, r in zip(E, R):
        g = [d["g"] for d in e]; run = 0; rel = []
        for i, x in enumerate(g):
            if x > 0: run += 1
            else:
                if run >= 30: rel.append(i)
                run = 0
        fire = [i for i, d in enumerate(e) if d["dfire"]]; n = len(e)
        if not rel: continue
        r0 = rel[0]; w = [d["dl"] for d in e[r0:r0 + 40]]; mx = max([x for x in w if x is not None] or [-99]); am = int(np.argmax([(-99 if x is None else x) for x in w]))
        ALL.append((s, r.get("task", "")[:44], bool(r.get("success", r.get("done"))), n, r0, n - r0, mx, am, [f - r0 for f in fire]))
print(f"{V}: 離した回 {len(ALL)}")
ok = [a for a in ALL if a[2]]; ng = [a for a in ALL if not a[2]]
d = np.array([a[5] for a in ok]); print(f"成功 {len(ok)}: 離してから終わりまでの step 中央 {np.median(d):.0f} 最小 {d.min()} 最大 {d.max()} | ≥8 が {int((d >= 8).sum())} 本・≥12 が {int((d >= 12).sum())} 本 | 分布 {np.bincount(np.minimum(d, 30))[:31].tolist()}")
print("成功の回で、離したあと done までの dl の最大: 中央 %.1f 最大 %.1f | dl > −1 が %d 本 | 点いた回 %d" % (np.median([a[6] for a in ok]), max(a[6] for a in ok), sum(a[6] > -1 for a in ok), sum(bool(a[8]) for a in ok)))
print(f"失敗(離したのに done なし){len(ng)}: 点いた {sum(bool(a[8]) for a in ng)} 本・点いた時刻(離してから) {sorted(f for a in ng for f in a[8])}")
if VB:
    for a in sorted(ALL, key=lambda a: -a[5] if a[2] else 0)[:14]: print("  ", a)

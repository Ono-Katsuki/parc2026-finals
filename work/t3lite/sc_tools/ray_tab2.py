#!/usr/bin/env python3
"""光線つき再生から、最初の閉じ始めの直前の「壁の中心 − 手の中心」c(閉じる線の上・外向きを +。負 = 手が外すぎ)と、その回の結果(公式の成功・厳密 = 支えも 1mm 以内)を並べる。
   usage: ray_tab2.py <版> <組_k…> [-v]"""
import sys, json, numpy as np, collections
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; D = "work/t3lite/fxh/"; T = []
for s in A:
    for r in (json.loads(l) for l in open(f"{D}ray_{V}_{s}.jsonl")):
        gw = np.asarray(r["gw"]); n = len(gw); ray = {int(x[0]): x for x in r.get("ray", [])}
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]
        x = next((ray[k] for t0 in cl[:1] for k in (t0 - 1, t0 - 2, t0) if k in ray), None)
        if x is None or not r.get("obj"): continue
        t0 = cl[0]; ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = {nm: max(v[t0:min(t0 + 25, n)]) for nm, v in ser.items() if nm != r["obj"] and v}; sm = max(sup.values()) if sup else 0.0
        allm = max([max(v) for nm, v in ser.items() if nm != r["obj"] and v] or [0.0]); op = np.asarray(r["op"])
        di, do = x[1], x[2]; hit = di >= 0 and do >= 0
        T.append(dict(s=s, task=r["task"], ep=r["rec"]["ep"], obj=r["obj"].rsplit("_", 1)[0], ok=r["done"] and not r["collided"], strict=r["done"] and allm < .001, done=r["done"], di=di, do=do, c=(di - do) / 2 if hit else None, th=90 - di - do if hit else None,
                      drag=float(np.linalg.norm(op[min(t0 + 12, n - 1), :2] - op[t0, :2])) * 1000, sm=sm * 1000, allm=allm * 1000, steps=r["steps"], az=x[3]))
print(V, len(T), "本(最初の閉じに光線の記録がある回)")
G = collections.defaultdict(list)
for t in T: G[t["obj"]].append(t)
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])):
    w = [t for t in v if t["c"] is not None and t["th"] < 30]
    if not w: print(f"  {k[:24]:24s} {len(v):3d} 本 薄い壁なし(中身の詰まった物 / 光線なし)成功 {sum(t['ok'] for t in v)} 厳密 {sum(t['strict'] for t in v)}"); continue
    c = np.array([t["c"] for t in w])
    print(f"  {k[:24]:24s} {len(v):3d} 本(壁 {len(w)})c 中央 {np.median(c):+5.1f}(最小 {c.min():+5.1f} 最大 {c.max():+5.1f}・|c|>7: {int((np.abs(c)>7).sum())})厚み {np.median([t['th'] for t in w]):4.1f} | 閉じの間に支え>1mm {sum(t['sm']>1 for t in v)} | 成功 {sum(t['ok'] for t in v)} 厳密 {sum(t['strict'] for t in v)}")
W = [t for t in T if t["c"] is not None and t["th"] < 30]; c = np.array([t["c"] for t in W])
for lo, hi in ((-99, -12), (-12, -7), (-7, -3), (-3, 3), (3, 7), (7, 99)):
    k = np.where((c >= lo) & (c < hi))[0]
    if len(k): print(f"  c {lo:+3d}〜{hi:+3d}mm: {len(k):3d} 本・閉じの間に支え>1mm {sum(W[i]['sm']>1 for i in k)}・公式の成功 {sum(W[i]['ok'] for i in k)}・厳密 {sum(W[i]['strict'] for i in k)}・引きずり 中央 {np.median([W[i]['drag'] for i in k]):4.1f}mm")
if VB:
    for t in sorted(W, key=lambda t: t["c"]): print(f"  {t['s']:9s} {t['obj'][:18]:18s} {t['task'][:40]:40s} ep{t['ep']} {'ok ' if t['ok'] else ('衝d' if t['done'] else '-- ')}{'厳' if t['strict'] else '  '}{t['steps']:4d} c {t['c']:+5.1f} 厚 {t['th']:4.1f} 引きずり {t['drag']:5.1f} 閉じの支え {t['sm']:5.1f} 全体 {t['allm']:5.1f}")

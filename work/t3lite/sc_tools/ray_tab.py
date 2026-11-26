#!/usr/bin/env python3
"""光線つき再生(ray_<版>_<組>_<k>.jsonl)から、閉じ始めの直前の「壁の中心 − 手の中心」(閉じる線の上・外向きを +)と壁の厚み、引きずり・支えの動きを並べる。
   usage: ray_tab.py <版> <組_k…> [-v]"""
import sys, json, numpy as np, collections
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; D = "work/t3lite/fxh/"; T = []
for s in A:
    for r in (json.loads(l) for l in open(f"{D}ray_{V}_{s}.jsonl")):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw); ray = {int(x[0]): x for x in r.get("ray", [])}
        if not r.get("obj") or len(op) != n: continue
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]; best = None
        for t0 in cl:
            lf = next((k for k in range(t0, min(t0 + 30, n)) if op[k, 2] - op[t0, 2] > .004), None)
            if lf is not None and op[min(lf + 12, n - 1), 2] - op[t0, 2] > .02: best = (t0, lf); break
        if best is None: continue
        t0, lf = best; x = ray.get(t0 - 1) or ray.get(t0 - 2)
        if x is None: continue
        di, do = x[1], x[2]
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = {nm: max(v[t0:min(lf + 8, n)]) for nm, v in ser.items() if nm != r["obj"] and v}; sm = max(sup.values()) if sup else 0.0
        T.append(dict(s=s, task=r["task"], ep=r["rec"]["ep"], obj=r["obj"].rsplit("_", 1)[0], ok=r["done"] and not r["collided"], done=r["done"], di=di, do=do, c=((di - do) / 2 if di >= 0 and do >= 0 else None), th=(90 - di - do if di >= 0 and do >= 0 else None),
                      gwl=gw[lf] * 2000, drag=float(np.linalg.norm(op[lf, :2] - op[t0, :2])) * 1000, sm=sm * 1000, steps=r["steps"], az=x[3]))
print(V, len(T), "本(掴んで持ち上げた回)")
G = collections.defaultdict(list)
for t in T: G[t["obj"]].append(t)
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])):
    c = np.array([t["c"] for t in v if t["c"] is not None]); 
    if not len(c): print(f"  {k[:24]:24s} {len(v):3d} 本 壁に当たらない(光線なし)"); continue
    th = np.array([t["th"] for t in v if t["c"] is not None])
    print(f"  {k[:24]:24s} {len(v):3d} 本 壁の中心−手 中央 {np.median(c):+5.1f}mm(四分位 {np.percentile(c,25):+5.1f}〜{np.percentile(c,75):+5.1f}・|c|>5: {int((np.abs(c)>5).sum())})厚み 中央 {np.median(th):4.1f} 引きずり 中央 {np.median([t['drag'] for t in v]):4.1f} 支え>1mm {sum(t['sm']>1 for t in v)}")
W = [t for t in T if t["c"] is not None]; c = np.abs([t["c"] for t in W]); sm = np.array([t["sm"] for t in W]); dr = np.array([t["drag"] for t in W])
for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 12), (12, 99)):
    k = (c >= lo) & (c < hi)
    if k.sum(): print(f"  |壁の中心−手| {lo:2d}〜{hi:2d}mm: {int(k.sum()):3d} 本・支え>1mm {int((sm[k]>1).sum())}・>0.3mm {int((sm[k]>.3).sum())}・引きずり 中央 {np.median(dr[k]):4.1f}mm・成功 {sum(W[i]['ok'] for i in np.where(k)[0])}")
if len(W) > 5: print(f"  相関(|c| と 引きずり){np.corrcoef(c, dr)[0,1]:+.2f}")
if VB:
    for t in sorted(T, key=lambda t: (t["obj"], -(abs(t["c"]) if t["c"] is not None else -1))): print(f"  {t['s']:9s} {t['obj'][:18]:18s} {t['task'][:34]:34s} ep{t['ep']} {'ok ' if t['ok'] else ('衝d' if t['done'] else '-- ')}{t['steps']:3d} 内 {t['di']:5.1f} 外 {t['do']:5.1f} c {('%+5.1f' % t['c']) if t['c'] is not None else '  -  '} 厚 {('%4.1f' % t['th']) if t['th'] is not None else ' -  '} 方位 {t['az']:+6.1f} 閉じ幅 {t['gwl']:4.1f} 引きずり {t['drag']:5.1f} 支え {t['sm']:5.1f}")

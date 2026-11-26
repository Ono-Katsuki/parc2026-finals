#!/usr/bin/env python3
"""★ 11/20 最初のコマの点(掴む点 pk・置く点 pl)が摂動でどれだけ動くか: 摂動つきの回の記録(T3_GLOG)と摂動なしの回の同じ本の記録を並べ、ずれと結末を突き合わせる。
   usage: pk_err.py <摂動つきの名前> <摂動なしの名前>   (fxh/<名前>_{0,1}.glog と .json)"""
import sys, json, numpy as np
S = "work/t3lite/fxh/"; A, B = sys.argv[1:3]; rows = []
for k in (0, 1):
    ga = [g for g in map(json.loads, open(f"{S}{A}_{k}.glog")) if g["nrq"] == 0]; gb = [g for g in map(json.loads, open(f"{S}{B}_{k}.glog")) if g["nrq"] == 0]; ra = json.load(open(f"{S}{A}_{k}.json")); rb = json.load(open(f"{S}{B}_{k}.json"))
    ra = ra if isinstance(ra, list) else ra.get("rows", ra.get("episodes")); rb = rb if isinstance(rb, list) else rb.get("rows", rb.get("episodes")); assert len(ga) == len(gb) == len(ra) == len(rb), (len(ga), len(gb), len(ra), len(rb))
    for a, b, r, r2 in zip(ga, gb, ra, rb):
        if a["pk"] is None or b["pk"] is None: rows.append((r["task"], r["ep"], None, None, None, r, r2, a, b)); continue
        d = np.asarray(a["pk"]) - np.asarray(b["pk"]); dl = None if a["pl"] is None or b["pl"] is None else np.asarray(a["pl"]) - np.asarray(b["pl"])
        rows.append((r["task"], r["ep"], float(np.linalg.norm(d[:2])), float(d[2]), None if dl is None else float(np.linalg.norm(dl[:2])), r, r2, a, b))
ok = lambda r: bool(r["done"] and not r["collided"])
E = np.array([r[2] for r in rows if r[2] is not None]) * 100; print(f"{A} vs {B}: {len(rows)} 本・掴む点の水平ずれ[cm] 中央 {np.median(E):.1f}・3cm 超 {(E > 3).sum()}・6cm 超 {(E > 6).sum()}・20cm 超 {(E > 20).sum()}")
L = np.array([r[4] for r in rows if r[4] is not None]) * 100; print(f"置く点の水平ずれ[cm] 中央 {np.median(L):.1f}・3cm 超 {(L > 3).sum()}・6cm 超 {(L > 6).sum()}・20cm 超 {(L > 20).sum()} / {len(L)}")
for nm, sel in (("両方 3cm 以内", lambda r: r[2] is not None and r[2] <= .03 and (r[4] is None or r[4] <= .03)), ("掴む点だけ 3cm 超", lambda r: r[2] is not None and r[2] > .03 and (r[4] is None or r[4] <= .03)), ("置く点だけ 3cm 超", lambda r: r[2] is not None and r[2] <= .03 and r[4] is not None and r[4] > .03), ("両方 3cm 超", lambda r: r[2] is not None and r[2] > .03 and r[4] is not None and r[4] > .03), ("点なし", lambda r: r[2] is None)):
    s = [r for r in rows if sel(r)]; print(f"  {nm}: {len(s)} 本・摂動つきの成功 {sum(ok(r[5]) for r in s)}・摂動なしの成功 {sum(ok(r[6]) for r in s)}")
if len(sys.argv) > 3:
    for r in rows: print(f"  {r[0][:58]:58s} ep{r[1]} 掴 {'-' if r[2] is None else '%.1f' % (r[2] * 100)} 高 {'-' if r[3] is None else '%+.1f' % (r[3] * 100)} 置 {'-' if r[4] is None else '%.1f' % (r[4] * 100)} | 摂動 {int(ok(r[5]))} 素 {int(ok(r[6]))} 種類 {r[7].get('kd')}/{r[8].get('kd')}")

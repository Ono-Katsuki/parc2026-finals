#!/usr/bin/env python3
"""縁つまみの閉じ始めの直前: サーバの物の読み(e + r0)と本当の物の原点の差を、手の向き(半径方向・+ = 手の側)と接線に分ける。頭が自分の読みから取った半径(手−読み)も並べる。
   usage: est_rad.py <版> <組_k…> [-v]"""
import sys, json, numpy as np, collections
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; D = "work/t3lite/fxh/"; G = collections.defaultdict(list)
for s in A:
    R = [json.loads(l) for l in open(f"{D}rp_{V}_{s}.jsonl")]; E = []
    for l in (json.loads(x) for x in open(f"{D}rq_{V}_{s}.dbg.jsonl")):
        if not E or l["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(l)
    if len(E) != len(R): print("★ 回の数が合わない", s, len(E), len(R)); continue
    for i, r in enumerate(R):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw)
        if not r.get("obj") or len(op) != n: continue
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]; best = None
        for t0 in cl:
            lf = next((k for k in range(t0, min(t0 + 30, n)) if op[k, 2] - op[t0, 2] > .004), None)
            if lf is not None and op[min(lf + 12, n - 1), 2] - op[t0, 2] > .02: best = (t0, lf); break
        if best is None: continue
        t0, lf = best
        if gw[lf] >= .012: continue
        by = {l["t"]: l for l in E[i]}; l = by.get(t0)   # シムの step t0−1 の観測 = サーバの t0
        if l is None: continue
        e = np.asarray(l["e"][:2]); est = e + np.asarray(l["r0"][:2]); tru = op[t0 - 1, :2]; u = (e - tru) / (np.linalg.norm(e - tru) + 1e-9); tv = np.array([-u[1], u[0]]); er = est - tru
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sm = max([max(v[t0:min(lf + 8, n)]) for nm, v in ser.items() if nm != r["obj"] and v] or [0.0])
        drag = float(np.linalg.norm(op[lf, :2] - op[t0, :2])); p0 = np.asarray(by[min(by)]["prior"][:2]) - op[0, :2]
        G[r["obj"].rsplit("_", 1)[0]].append((float(er @ u), float(er @ tv), float(np.linalg.norm(e - est)), float(np.linalg.norm(e - tru)), drag, sm, float(np.linalg.norm(p0)), float(l["e"][2] + l["r0"][2] - op[t0 - 1, 2])))
        if VB: print(f"  {s:9s} {r['task'][:40]:40s} ep{r['rec']['ep']} 読みの誤差 半径 {er @ u * 1000:+5.1f} 接線 {er @ tv * 1000:+5.1f} 高さ {(l['e'][2] + l['r0'][2] - op[t0 - 1, 2]) * 1000:+5.1f} | 手−読み {np.linalg.norm(e - est) * 1000:5.1f} 手−本当 {np.linalg.norm(e - tru) * 1000:5.1f} 引きずり {drag * 1000:5.1f} 支え {sm * 1000:4.1f} 最初の見当 {np.linalg.norm(p0) * 1000:5.1f}")
print(V, "物ごと(mm): 読みの誤差(半径・+ = 手の側 / 接線)・手−読み(頭が取った半径)・手−本当・引きずり・支え 1mm 超")
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v) * 1000
    print(f"  {k[:22]:22s} {len(v):3d} 本 半径の誤差 中央 {np.median(a[:,0]):+5.1f}(四分位 {np.percentile(a[:,0],25):+5.1f}〜{np.percentile(a[:,0],75):+5.1f}) 接線 中央 {np.median(a[:,1]):+5.1f}(|.| 中央 {np.median(np.abs(a[:,1])):4.1f}) 高さ {np.median(a[:,7]):+5.1f} | 手−読み {np.median(a[:,2]):5.1f} 手−本当 {np.median(a[:,3]):5.1f} 引きずり {np.median(a[:,4]):4.1f} 支え {int((a[:,5] > 1).sum())}")

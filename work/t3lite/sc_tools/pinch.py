#!/usr/bin/env python3
"""掴みのずれ: 閉じ始めから持ち上げ始めまでに物が水平にどれだけ引きずられたか・最初に物が動いた時の指幅・その間に支え(ほかの物)が動いたか。
   usage: pinch.py <版> <組_k…> [-v]   (再生 rp_<版>_<組_k>.jsonl と軌跡 rq_<版>_<組>_tj)"""
import sys, json, numpy as np
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; D = "work/t3lite/fxh/"; T = []
for s in A:
    for r in (json.loads(l) for l in open(f"{D}rp_{V}_{s}.jsonl")):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw)
        if not r.get("obj") or len(op) != n: continue
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]
        best = None
        for t0 in cl:   # 物が持ち上がった閉じ(その閉じのあと 25 step 以内に物が 2cm 上がる)
            lf = next((k for k in range(t0, min(t0 + 30, n)) if op[k, 2] - op[t0, 2] > .004), None)
            if lf is not None and op[min(lf + 12, n - 1), 2] - op[t0, 2] > .02: best = (t0, lf); break
        if best is None: continue
        t0, lf = best; dxy = np.linalg.norm(op[t0:lf + 1, :2] - op[t0, :2], axis=1); drag = float(dxy[-1]); mv = next((k for k in range(t0, lf + 1) if dxy[k - t0] > 3e-4), None)
        tj = np.load(f"{D}rq_{V}_{s.rsplit('_', 1)[0]}_tj/{r['task']}_ep{r['rec']['ep']}.npz")["traj"]; e = tj[:, :3]
        he = e[min(t0, len(e) - 1), :2] - op[t0, :2]; dv = op[lf, :2] - op[t0, :2]; ehm = float(np.linalg.norm(e[min(lf, len(e) - 1), :2] - e[min(t0, len(e) - 1), :2]))
        cs = float(np.dot(dv, he) / (np.linalg.norm(dv) * np.linalg.norm(he) + 1e-9)) if drag > 1e-3 else float("nan")
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = {nm: (max(v[t0:min(lf + 8, n)]) if v else 0.0) for nm, v in ser.items() if nm != r["obj"]}
        sm = max(sup.values()) if sup else 0.0; sn = max(sup, key=sup.get) if sup else ""
        T.append(dict(s=s, task=r["task"], ep=r["rec"]["ep"], ok=r["done"] and not r["collided"], done=r["done"], t0=t0, lf=lf, drag=drag, w1=float(gw[mv]) if mv is not None else float("nan"), wf=float(gw[lf]), he=float(np.linalg.norm(he)), cs=cs, sm=sm, sn=sn, ooi=sn in r["ooi"], ehm=ehm, steps=r["steps"]))
print(V, "掴んで持ち上げた回", len(T))
for nm, f in (("つまみ(閉じた幅 < 12mm)", lambda t: t["wf"] < .012), ("広い物(≥ 12mm)", lambda t: t["wf"] >= .012)):
    X = [t for t in T if f(t)]
    if not X: continue
    dr = np.array([t["drag"] for t in X]) * 1000; sm = np.array([t["sm"] for t in X]) * 1000
    print(f" {nm}: {len(X)} 本・引きずり 中央 {np.median(dr):.1f}mm・5mm 超 {int((dr > 5).sum())}・10mm 超 {int((dr > 10).sum())} | 支えが 1mm 超 {int((sm > 1).sum())} 本")
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 99)):
        k = (dr >= lo) & (dr < hi); print(f"    引きずり {lo}〜{hi}mm: {int(k.sum())} 本・支えが 1mm 超 {int((sm[k] > 1).sum())}・done {sum(X[i]['done'] for i in np.where(k)[0])}・成功 {sum(X[i]['ok'] for i in np.where(k)[0])}")
if VB:
    for t in sorted(T, key=lambda t: -t["drag"]):
        print(f"  {t['s']:9s} {t['task'][:44]:44s} ep{t['ep']} {'ok ' if t['ok'] else ('衝d' if t['done'] else '-- ')}{t['steps']:3d} 閉 t{t['t0']:3d} 上 t{t['lf']:3d} 引きずり {t['drag']*1000:5.1f}mm 動き始めの幅 {t['w1']*1000:5.1f} 閉じた幅 {t['wf']*1000:5.1f} 手−物 {t['he']*1000:5.1f}mm cos {t['cs']:+.2f} 手の動き {t['ehm']*1000:4.1f} 支え {t['sn'][:14]} {t['sm']*1000:5.1f}mm{'(関心物)' if t['ooi'] else ''}")

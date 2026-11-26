#!/usr/bin/env python3
"""つまみの半径の誤差: 閉じ始めの手−物の水平距離(狙った半径)と、閉じ終わり(持ち上げ始め)の手−物の距離(実際につまんだ壁の半径)を物ごとに並べる。
   usage: pinch2.py <版> <組_k…>"""
import sys, json, numpy as np, collections
V = sys.argv[1]; A = sys.argv[2:]; D = "work/t3lite/fxh/"; G = collections.defaultdict(list)
for s in A:
    for r in (json.loads(l) for l in open(f"{D}rp_{V}_{s}.jsonl")):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw)
        if not r.get("obj") or len(op) != n: continue
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]; best = None
        for t0 in cl:
            lf = next((k for k in range(t0, min(t0 + 30, n)) if op[k, 2] - op[t0, 2] > .004), None)
            if lf is not None and op[min(lf + 12, n - 1), 2] - op[t0, 2] > .02: best = (t0, lf); break
        if best is None: continue
        t0, lf = best
        if gw[lf] >= .012: continue
        e = np.load(f"{D}rq_{V}_{s.rsplit('_', 1)[0]}_tj/{r['task']}_ep{r['rec']['ep']}.npz")["traj"][:, :3]
        if lf >= len(e): continue
        h0 = float(np.linalg.norm(e[t0, :2] - op[t0, :2])); h1 = float(np.linalg.norm(e[lf, :2] - op[lf, :2])); dz = float(e[t0, 2] - op[t0, 2])
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sm = max([max(v[t0:min(lf + 8, n)]) for nm, v in ser.items() if nm != r["obj"] and v] or [0.0])
        G[r["obj"].rsplit("_", 1)[0]].append((h0, h1, dz, sm, float(np.linalg.norm(op[lf, :2] - op[t0, :2]))))
print(V, "物ごと: 狙った半径(閉じ始めの手−物)・つまんだ半径(持ち上げ始めの手−物)・差・手の高さ(物の中心から)・支えが 1mm 超")
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v) * 1000; d = a[:, 0] - a[:, 1]
    print(f"  {k[:26]:26s} {len(v):3d} 本 狙い 中央 {np.median(a[:,0]):5.1f}(幅 {a[:,0].min():4.0f}〜{a[:,0].max():4.0f}) つまんだ 中央 {np.median(a[:,1]):5.1f}(幅 {a[:,1].min():4.0f}〜{a[:,1].max():4.0f}) 差 中央 {np.median(d):+5.1f}・+5 超 {int((d > 5).sum())}・−5 未満 {int((d < -5).sum())} 高さ {np.median(a[:,2]):5.1f} 支え {int((a[:,3] > 1).sum())}")

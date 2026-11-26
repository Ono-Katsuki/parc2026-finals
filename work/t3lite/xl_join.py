#!/usr/bin/env python3
"""★ 11/20 サーバの記録(T3_XLOG)と評価の記録(PARC_T3_GDUMP)を試行ごとに突き合わせ、done_d と同じ形(x・y・g)にする。
   試行の境目 = 聞き直しの直後でない reset。reset の t(直前の試行の step 数)と評価側の step 数が合わなければ止まる。
   g = [物−置き先の水平, 高さ, 手−物, 指, 聞き直しの回数, 0]。目標の組が複数のときは、その区間で手が最も近づいた物の組を使う。
   usage: xl_join.py <名前(xl/<名前>_{0,1})> [出力 done_d/<名前>]"""
import sys, json, numpy as np
from pathlib import Path
S = Path("work/t3lite"); nm = sys.argv[1]; out = S / "done_d" / (sys.argv[2] if len(sys.argv) > 2 else nm); out.mkdir(parents=True, exist_ok=True); tot = [0, 0, 0]
for k in (0, 1):
    eps = []; cur = None; prev_req = False
    for l in open(S / f"xl/{nm}_{k}.xlog"):
        r = json.loads(l)
        if "req" in r: prev_req = True; continue
        if "reset" in r:
            if not prev_req:
                if cur is not None: cur["T"] = r["t"]
                cur = {"rows": [], "T": None}; eps.append(cur)
            prev_req = False; continue
        prev_req = False; cur["rows"].append(r)
    eps = [e for e in eps if e["T"] != 0 or e is eps[-1]]; gd = sorted((S / f"xl/{nm}_{k}").glob("*.npz"))
    if len(eps) == len(gd) + 1 and not eps[-1]["rows"]: eps.pop()
    assert len(eps) == len(gd), (len(eps), len(gd))
    for e, p in zip(eps, gd):
        z = np.load(p); m = json.loads(str(z["meta"])); P = z["P"]; T = len(P); assert e["T"] in (None, T), (p, e["T"], T); tot[0] += 1
        if not e["rows"] or P.shape[1] == 0: continue
        t = np.array([r["t"] for r in e["rows"]]) - 1; assert t.max() < T; x = np.array([r["x"] for r in e["rows"]], np.float32); y = np.zeros((len(t), 14), np.float32); y[:, 6] = [r["g"] for r in e["rows"]]; nrq = np.array([r["nrq"] for r in e["rows"]], np.float32)
        g = np.zeros((len(t), 6), np.float32); g[:, 3] = z["grip"][t]; g[:, 4] = nrq
        for q in np.unique(nrq):
            i = np.where(nrq == q)[0]; j = int(np.argmin(P[t[i], :, 2].min(0))); g[i, :3] = P[t[i], j]
        np.savez_compressed(out / f"{m['task'][:120]}_{m['ep']}.npz", x=x, y=y, g=g, dl=np.array([r["dl"] for r in e["rows"]], np.float32), t=t, meta=json.dumps(m)); tot[1] += 1; tot[2] += len(t)
print("XLJOIN", nm, "試行 %d 記録あり %d コマ %d" % tuple(tot))

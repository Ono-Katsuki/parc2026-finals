#!/usr/bin/env python3
"""流し直しの記録から、done の回で「閉じ」より後(運び・置き・離し・離した後)に動かした物以外が 1mm 超動いた回を並べる:
   動いた物・最初に 1mm を超えた step・最初に開いた step・そのときの物の高さと最後の高さ(落とした高さ)・接触の数(相手ごと)。
   usage: rel_cases.py <版> <組_k…>"""
import json, sys, numpy as np
D = "work/t3lite/fxh/"; V = sys.argv[1]
for s in sys.argv[2:]:
    for r in (json.loads(l) for l in open(f"{D}rp_{V}_{s}.jsonl")):
        if not r["done"] or not r.get("obj"): continue
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); gw = np.asarray(r["gw"]); n = len(gw); op = np.asarray(r["op"])
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]; t0 = cl[0] if cl else 0
        opn = [k for k in range(t0 + 15, n) if gw[k] > gw[k - 1] + 5e-4]; to = opn[0] if opn else n - 1
        for nm, v in ser.items():
            if nm == r["obj"] or not v or max(v) < 1e-3: continue
            t1 = next(k for k, x in enumerate(v) if x > 1e-3)
            if t1 < t0 + 25: continue
            zt = op[min(to, n - 1), 2]; zf = op[-1, 2]
            con = {k: c for k, c in r["con"].items() if c and nm in k}
            print(f"{s:8s} ep{r['ep']:2d} {r['task'][:44]:44s} {nm[:20]:20s}{'(関心物)' if nm in r.get('ooi', []) else '':6s} 最大 {1000 * max(v):6.1f}mm 超えた t {t1:3d} 閉じ t {t0:3d} 開き t {to:3d} step {n:3d} | 物の高さ 開き {zt:.3f} → 終わり {zf:.3f}(落ち {1000 * (zt - zf):5.1f}mm)| 超えた頃の物の速さ {1000 * float(np.linalg.norm(op[min(t1, n - 1)] - op[max(t1 - 1, 0)])):5.1f}mm/step | 接触 {con}")

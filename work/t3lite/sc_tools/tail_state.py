#!/usr/bin/env python3
"""失敗の回の最後の 100 step の様子: 手の動いた幅・持ち読みの割合・閉じの数・指の幅・聞き直し。型 = 止まり(手の動き < 1cm)/ 空掴みの繰り返し(閉じ ≥ 3)/ ほか。
   usage: tail_state.py <fxh/rq_<版>_<組>_<k>> ..."""
import json, sys, numpy as np, collections
C = collections.Counter()
for b in sys.argv[1:]:
    R = json.load(open(b + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", []))
    E = []
    for l in open(b + ".dbg.jsonl"):
        if not l.startswith("{"): continue
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    assert len(E) == len(R), (len(E), len(R))
    for i, (e, r) in enumerate(zip(E, R)):
        if r.get("done") and not r.get("collided"): C["成功"] += 1; continue
        if r.get("done"): C["done だが衝突"] += 1; continue
        T = e[-100:]; P = np.array([x["e"] for x in T]); rng = float(np.linalg.norm(P.max(0) - P.min(0))); g = [x["g"] for x in T]
        ncl = sum(1 for j in range(1, len(g)) if g[j] > 0 and g[j - 1] <= 0); hl = np.mean([bool(x["held"]) for x in T]); w = np.mean([x["w"] for x in T]); gp = np.mean([x["g"] > 0 for x in T])
        r0 = np.array(T[-1]["r0"]); r1 = np.array(T[-1]["r1"])
        kind = "止まり" if rng < 0.01 else ("空掴みの繰り返し" if ncl >= 3 else "動いている")
        sub = ("持ち読み" if hl > .8 else ("持たない読み" if hl < .2 else "混じり")); C[kind + "・" + sub] += 1
        print(f"{b.split('rq_')[-1][-9:]} {i:2d} {r['task'][:10]} {r['task'][-30:]:30s} {'衝' if r.get('collided') else '--'} {kind}・{sub} 幅 {100 * rng:5.1f}cm 閉じ {ncl:2d} 持ち {hl:.2f} 閉指令 {gp:.2f} w {w:.4f} 聞直 {T[-1]['nrq']} r0 {np.round(100 * r0, 1)} r1 {np.round(100 * r1, 1)} 上がり {100 * r.get('obj_lift_max', 0):.0f}")
for k, v in sorted(C.items(), key=lambda kv: -kv[1]): print(v, k)

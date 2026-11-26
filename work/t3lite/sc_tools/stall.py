#!/usr/bin/env python3
"""「閉じる指令のまま・持っていない扱い・指は広いまま(w ≥ .03)」が N step 以上続いた回を数える。 usage: stall.py <N> <版> <組_k…>"""
import json, sys, os, numpy as np
N = int(sys.argv[1]); nm = sys.argv[2]; D = "work/t3lite/fxh/"; TOT = [0, 0, 0, 0]
for s in sys.argv[3:]:
    if not os.path.exists(f"{D}rq_{nm}_{s}.dbg.jsonl"): continue
    J = json.load(open(f"{D}rq_{nm}_{s}.json")); E = []
    for l in (json.loads(x) for x in open(f"{D}rq_{nm}_{s}.dbg.jsonl")):
        if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
        E[-1].append(l)
    if len(E) != len(J): print(s, "回の数が合わない", len(E), len(J)); continue
    for i, (e, r) in enumerate(zip(E, J)):
        ok = r["done"] and not r["collided"]; run = 0; best = (0, 0); 
        for k, l in enumerate(e):
            run = run + 1 if (l["g"] > 0 and not l["held"] and l["w"] >= .03) else 0
            if run > best[0]: best = (run, k)
        TOT[0] += 1; TOT[1] += ok
        if best[0] >= N:
            TOT[2] += 1; TOT[3] += ok; a = e[best[1] - best[0] + 1]; b = e[best[1]]; ws = [x["w"] for x in e[best[1] - best[0] + 1: best[1] + 1]]
            print(f"  {s} ep{i:2d} {r['task'][:40]:40s} {'ok ' if ok else ('衝d' if r['done'] else '-- ')}{r['steps']:3d} | t{a['t']}〜{b['t']}({best[0]} step) 幅 {min(ws):.4f}〜{max(ws):.4f} 手の動き {np.round((np.asarray(b['e']) - np.asarray(a['e'])) * 100, 1)}cm r0 {np.round(np.asarray(a['r0']) * 100, 1)} lf {a['lf']:+.0f} nz {a.get('nz', '?')}")
print(f"{nm}: 全 {TOT[0]} 本(成功 {TOT[1]})・閉じたまま持てていない扱いが {N} step 以上 = {TOT[2]} 本(成功 {TOT[3]})")

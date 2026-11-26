#!/usr/bin/env python3
"""hf_sim.py + 掛け金: 一度 n step 続いて立ったら、閉じる指令・指 1 ≥ .03・S < 最大 − δ・急に閉じていない(dS > −3e-4)の間は立ったまま。
   今の判定(dbg の held)が 0 で新しい規則が 1 の最初の step を回ごとに出す。 usage: hf_sim2.py <δ mm> <n> <rp の jsonl> <dbg の jsonl>"""
import json, sys, numpy as np
dl, n = float(sys.argv[1]) / 1000, int(sys.argv[2]); R = [json.loads(l) for l in open(sys.argv[3])]; E = []
for l in (json.loads(x) for x in open(sys.argv[4])):
    if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
    E[-1].append(l)
assert len(E) == len(R), (len(E), len(R)); T = [0, 0, 0, 0]
for i, (r, e) in enumerate(zip(R, E)):
    if not r.get("g2"): continue
    g2 = np.asarray(r["g2"]); op = np.asarray(r["op"]); D = {l["t"] - 1: l for l in e}; ok = r["done"] and not r["collided"]; T[0] += 1; T[1] += ok
    opn = False; smax = 0.0; sp = None; run = 0; lat = False; first = None; gc = -1.0; nd = 0
    for t in range(len(g2)):
        l = D.get(t)
        if l is None: continue
        w, f2 = float(g2[t, 0]), -float(g2[t, 1]); S = w + f2; opn = opn or w > .036; smax = max(smax, S); dS = None if sp is None else S - sp; sp = S
        base = gc > 0 and opn and w >= .03 and S < smax - dl and dS is not None and dS > -3e-4
        run = run + 1 if (base and dS <= 4e-5) else 0; lat = base and (lat or run >= n)
        if lat and not l["held"]:
            nd += 1
            if first is None: first = (t, w, f2, S, smax, np.asarray(l["e"]) - op[min(t, len(op) - 1)], run)
        gc = 1.0 if l["g"] > 0 else -1.0
    if first:
        t, w, f2, S, smax, hd, run = first; T[2] += 1; T[3] += ok
        print(f"  ep{i:2d} {r['task'][:44]:44s} {'ok ' if ok else ('衝d' if r['done'] else '-- ')}{r['steps']:3d} | 最初の食い違い t{t}({'立ち上がり' if run == n else '掛け金の間'}) 指1 {w * 1000:.2f} 指2 {f2 * 1000:.2f} 和 {S * 1000:.2f}(最大 {smax * 1000:.2f})・食い違う step {nd}・手−物 水平 {np.linalg.norm(hd[:2]) * 100:.1f}cm 高さ {hd[2] * 100:+.1f}cm")
print(f"{sys.argv[3].split('/')[-1]}: g2 のある {T[0]} 本(成功 {T[1]})・食い違いのある回 {T[2]} 本(うち成功 {T[3]})")

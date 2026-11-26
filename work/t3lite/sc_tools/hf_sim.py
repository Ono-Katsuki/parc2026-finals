#!/usr/bin/env python3
"""指 2 本の和で読む「幅の広い物を挟んだ」の規則を、記録(dbg + 流し直しの g2)の上で開ループに当てる。最初に今の判定と食い違う step だけを見る(その先は軌跡が変わるので読まない)。
   規則: 自分の直前の指令が閉じる・一度開き切った・指 1 ≥ .03・和 S < これまでの S の最大 − δ・S が止まっている(−3e-4 < dS ≤ 4e-5)が n step 続いた
   usage: hf_sim.py <δ mm> <n> <rp の jsonl> <dbg の jsonl> [-v]"""
import json, sys, numpy as np
dl, n = float(sys.argv[1]) / 1000, int(sys.argv[2]); R = [json.loads(l) for l in open(sys.argv[3])]; E = []; V = "-v" in sys.argv
for l in (json.loads(x) for x in open(sys.argv[4])):
    if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
    E[-1].append(l)
assert len(E) == len(R), (len(E), len(R)); T = [0, 0, 0, 0, 0]
for i, (r, e) in enumerate(zip(R, E)):
    if not r.get("g2"): continue
    g2 = np.asarray(r["g2"]); op = np.asarray(r["op"]); D = {l["t"] - 1: l for l in e}; ok = r["done"] and not r["collided"]; T[0] += 1; T[1] += ok
    opn = False; smax = 0.0; sp = None; run = 0; first = None; early = None; gc = -1.0
    for t in range(len(g2)):
        l = D.get(t)
        if l is None: continue
        w, f2 = float(g2[t, 0]), -float(g2[t, 1]); S = w + f2; opn = opn or w > .036; smax = max(smax, S)
        c = gc > 0 and opn and w >= .03 and S < smax - dl and sp is not None and -3e-4 < S - sp <= 4e-5; run = run + 1 if c else 0; sp = S
        if run >= n and not l["held"] and first is None:
            later = next((k for k in range(t, len(g2)) if D.get(k) and D[k]["held"]), None); hd = np.asarray(l["e"]) - op[min(t, len(op) - 1)]
            first = (t, w, f2, S, smax, later, hd)
        if run >= 1 and l["held"] and early is None and first is None: early = (t, run)
        gc = 1.0 if l["g"] > 0 else -1.0
    if first:
        t, w, f2, S, smax, later, hd = first; T[2] += 1; T[3] += ok; lat = "今の判定は出ないまま" if later is None else f"今の判定は {later - t} step 後"
        print(f"  ep{i:2d} {r['task'][:44]:44s} {'ok ' if ok else ('衝d' if r['done'] else '-- ')}{r['steps']:3d} | 新しい規則 t{t} 指1 {w * 1000:.2f} 指2 {f2 * 1000:.2f} 和 {S * 1000:.2f}(最大 {smax * 1000:.2f})・{lat}・手−物 水平 {np.linalg.norm(hd[:2]) * 100:.1f}cm 高さ {hd[2] * 100:+.1f}cm")
    elif V and early: print(f"  ep{i:2d} {r['task'][:44]:44s} 今の判定が先(t{early[0]}・新しい規則の続き {early[1]})")
print(f"{sys.argv[3].split('/')[-1]}: g2 のある {T[0]} 本(成功 {T[1]})・新しい規則が今の判定より先に出る回 {T[2]} 本(うち成功 {T[3]})")

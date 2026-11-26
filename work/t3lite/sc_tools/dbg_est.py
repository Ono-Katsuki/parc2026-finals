#!/usr/bin/env python3
"""サーバの見当(e + r0 = 掴む点の読み)と本当の掴む点(物の原点 + 名目のずれ)の差を、閉じ始めまでの step で並べる。
   usage: dbg_est.py <版> <組_k> <ep,…> <名目 x,y mm>"""
import json, sys, numpy as np
nm, s = sys.argv[1], sys.argv[2]; EP = [int(v) for v in sys.argv[3].split(",")]; NOM = np.array([float(v) for v in sys.argv[4].split(",")]) / 1000; D = "work/t3lite/fxh/"
R = [json.loads(l) for l in open(f"{D}rp_{nm}_{s}.jsonl")]; L = [json.loads(l) for l in open(f"{D}rq_{nm}_{s}.dbg.jsonl")]
E = []; 
for l in L:
    if not E or l["t"] <= E[-1][-1]["t"]: E.append([])
    E[-1].append(l)
print("回の数", len(E), len(R))
for i in EP:
    r = R[i]; gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); c0 = next((t for t in range(1, len(gw)) if gw[t] < gw[t - 1] - 5e-4), None)
    by = {l["t"]: l for l in E[i]}; out = []; p = np.asarray(by[min(by)]["prior"][:2])
    for t in [c0 - 40, c0 - 30, c0 - 20, c0 - 12, c0 - 8, c0 - 5, c0 - 3, c0 - 1, c0, c0 + 1]:
        l = by.get(t + 1) or by.get(t)   # サーバの t は 1 始まり(t 回目の /act)→ シムの step t の観測は サーバの t+1
        if l is None or t < 0: continue
        est = np.asarray(l["e"][:2]) + np.asarray(l["r0"][:2]); tru = op[t, :2] + NOM; d = (est - tru) * 1000; h = (np.asarray(l["e"][:2]) - tru) * 1000
        out.append(f"t{t}: 読み {d[0]:+5.1f},{d[1]:+5.1f} 手 {h[0]:+5.1f},{h[1]:+5.1f} z{l['e'][2]:.3f}{'H' if l['held'] else ''}")
    print(f"ep{i} {'ok ' if r['done'] and not r['collided'] else '-- '}{r['steps']} 閉じ t{c0} 最初の見当−本当 {np.round((p - op[0, :2] - NOM) * 1000, 1)} | " + " | ".join(out))

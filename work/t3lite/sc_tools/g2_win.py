#!/usr/bin/env python3
"""流し直しの指 2 本(g2)を、dbg の指令・持ち判定と並べる。 usage: g2_win.py <rp の jsonl> <dbg の jsonl> <ep> <t0> <t1> [間引き]"""
import json, sys, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; ep, t0, t1 = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); K = int(sys.argv[6]) if len(sys.argv) > 6 else 1; E = []
for l in (json.loads(x) for x in open(sys.argv[2])):
    if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
    E[-1].append(l)
r = R[ep]; g2 = np.asarray(r["g2"]); e = {l["t"] - 1: l for l in E[ep]}; print(r["task"][:50], "ep", ep, "steps", r["steps"], "g2 の行", len(g2), "開き切りの最大 指1", g2[:, 0].max().round(5), "指2", (-g2[:, 1]).max().round(5), "和", (g2[:, 0] - g2[:, 1]).max().round(5))
for t in range(t0, min(t1, len(g2)), K):
    l = e.get(t); print(f"  sim t{t:3d} 指1 {g2[t, 0] * 1000:6.2f} 指2 {-g2[t, 1] * 1000:6.2f} 和 {(g2[t, 0] - g2[t, 1]) * 1000:6.2f}mm" + (f" | サーバ t{l['t']} w {l['w'] * 1000:.2f} g {l['g']:+.1f} hf {int(bool(l['hf']))} held {int(l['held'])}" if l else ""))

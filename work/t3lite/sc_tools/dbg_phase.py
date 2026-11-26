#!/usr/bin/env python3
"""1 回の dbg を、状態(held・lf の符号・hf・指令 g・nrq)が変わる所で区切って並べる。 usage: dbg_phase.py <版> <組_k> <ep> [t0 t1 = 毎 step で出す範囲]"""
import json, sys, numpy as np
nm, s, ep = sys.argv[1], sys.argv[2], int(sys.argv[3]); R = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None; D = "work/t3lite/fxh/"; E = []
for l in (json.loads(x) for x in open(f"{D}rq_{nm}_{s}.dbg.jsonl")):
    if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
    E[-1].append(l)
e = E[ep]; print(nm, s, "ep", ep, "回の数", len(E), "行", len(e), "指示:", e[0].get("ins", "")[:80]); key = lambda l: (bool(l["held"]), l["lf"] > 0, bool(l["hf"]), l["g"] > 0, l["nrq"]); st = 0
for i in range(1, len(e) + 1):
    if i == len(e) or key(e[i]) != key(e[st]):
        a, b = e[st], e[i - 1]; print(f"  t{a['t']:3d}〜{b['t']:3d} held {int(a['held'])} lf {'+' if a['lf'] > 0 else '-'} hf {int(bool(a['hf']))} g {'閉' if a['g'] > 0 else '開'} nrq {a['nrq']} | 手 z {a['e'][2]:.3f}→{b['e'][2]:.3f} 幅 {a['w']:.3f}→{b['w']:.3f} r0 {np.round(np.asarray(a['r0']) * 100, 1)}→{np.round(np.asarray(b['r0']) * 100, 1)} dl {a.get('dl', 0):+.1f}→{b.get('dl', 0):+.1f}{' ★dfire' if any(x.get('dfire') for x in e[st:i]) else ''}"); st = i
if R:
    for l in e:
        if R[0] <= l["t"] <= R[1]: print(f"   t{l['t']:3d} held {int(l['held'])} lf {l['lf']:+.2f} hf {int(bool(l['hf']))} w {l['w']:.4f} g {l['g']:+.0f} e {np.round(l['e'], 3)} r0 {np.round(np.asarray(l['r0']) * 100, 1)} r1 {np.round(np.asarray(l['r1']) * 100, 1)} dl {l.get('dl', 0):+.2f} ncl {l.get('ncl')}")

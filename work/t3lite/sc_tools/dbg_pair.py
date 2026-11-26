#!/usr/bin/env python3
"""2 つの版の同じ回を、サーバの記録(dbg)で step を並べて出す(11/23)。
   出す数: t・手の高さ e_z・物の見当 r0(手から)・置き場の見当 r1(手から)の水平と高さ・held・指の指令 g・指の幅 w・掛け金 zps・聞き直しの数 nrq。
   usage: dbg_pair.py <版a> <版b> <組_k> <課題の一部> <ep> <t0> <t1> [刻み]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; va, vb, sk, T, ep, t0, t1 = sys.argv[1:8]; ep, t0, t1 = int(ep), int(t0), int(t1); st = int(sys.argv[8]) if len(sys.argv) > 8 else 1
def load(ver):
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for j, E in zip(J, eps):
        if T in j["task"] and j["ep"] == ep: return j, {d["t"]: d for d in E}
A = load(va); B = load(vb)
f = lambda d: "—" if d is None else f"ez {d['e'][2]:.3f} r0 {np.hypot(*d['r0'][:2]) * 100:4.1f}/{d['r0'][2] * 100:+5.1f} r1 {np.hypot(*d['r1'][:2]) * 100:4.1f}/{d['r1'][2] * 100:+5.1f} h{int(d['held'])} g{d['g']:+.1f} w{d['w']:.4f} z{int(bool(d.get('zps')))} q{d['nrq']} lf{d['lf']:+.2f}"
for t in range(t0, t1 + 1, st): print(f"t={t:3d} | {f(A[1].get(t))} ‖ {f(B[1].get(t))}")

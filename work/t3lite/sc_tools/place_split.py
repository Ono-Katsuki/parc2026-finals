#!/usr/bin/env python3
"""置いた物が置き場の中心からずれた分を 3 つに分ける(11/23・物を 3cm 上げた回・水平[cm]・離す指令の 1 つ前の step で読む)。
   ずれ = (本当の物 − 物の見当) + (物の見当 − 置き場の見当) + (置き場の見当 − 本当の置き場)。 物の見当 = 手 + r0、置き場の見当 = 手 + r1。
   置き場が物(皿・椀)の課題は dest_pos.py の書き出しを使う(done の幅は中心どうし 3cm)。領域は tgt0(幅はおよそ ±6cm)。
   usage: place_split.py <版> <組_k …> [-v] [-a(領域も並べる)]"""
import json, sys, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; rows = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9; f = P + f"dest_{sk}.json"; DE = json.load(open(f)) if os.path.exists(f) else {}
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur); R = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); R[(r["task"], r["ep"])] = r
    for j, E in zip(J, eps):
        r = R.get((j["task"], j["ep"]))
        if r is None: continue
        op = np.array(r["op"]); gw = np.array(r["gw"]); lift = op[:, 2] - op[0, 2]; up = np.where(lift > .03)[0]
        if len(up) == 0: continue
        Eu = [d for d in E if d["t"] >= up[0]]; rl = [i for i, d in enumerate(Eu) if d["g"] < 0]   # 離す指令(上げたあと初めて g < 0)の 1 つ前の行。離さず done なら最後の行
        if not Eu: continue
        dr = Eu[max(rl[0] - 1, 0)] if rl else Eu[-1]
        if not dr["held"]: continue
        tg = r.get("tgt0"); kind = "領域"
        if tg is None:
            dp = DE.get(j["task"]); kind = "物"
            if dp is None or j["ep"] >= len(dp["pos"]) or dp["goal"][0][1] not in dp["pos"][j["ep"]]: continue
            tg = dp["pos"][j["ep"]][dp["goal"][0][1]]
        tg = np.array(tg); d = dr; e = np.array(d["e"][:3]); oe = e + np.array(d["r0"][:3]); pe = e + np.array(d["r1"][:3]); ot = op[min(max(d["t"], 0), len(op) - 1)]
        v1 = (ot - oe)[:2] * 100; v2 = (oe - pe)[:2] * 100; v3 = (pe - tg)[:2] * 100; fin = (op[-1] - tg)[:2] * 100
        rows.append((kind, sk, j["task"][:46], j["ep"], bool(j["done"]), float(np.hypot(*v1)), float(np.hypot(*v2)), float(np.hypot(*v3)), float(np.hypot(*(v1 + v2 + v3))), float(np.hypot(*fin)), v1, v3))
for kind in ("領域", "物"):
    X = [r for r in rows if r[0] == kind]
    if not X: continue
    A = np.array([r[5:10] for r in X]); dn = np.array([r[4] for r in X]); q = lambda v: f"中央 {np.median(v):.1f}・90% {np.percentile(v, 90):.1f}"
    print(f"{ver} 置き場 = {kind}: 離した {len(X)} 本(done {int(dn.sum())})| 本当の物 − 物の見当 {q(A[:, 0])} | 物の見当 − 置き場の見当 {q(A[:, 1])} | 置き場の見当 − 本当 {q(A[:, 2])} | 終わりの物 − 置き場 {q(A[:, 4])}cm・3cm 以内 {int((A[:, 4] < 3).sum())}/{len(X)}・2cm 以内 {int((A[:, 4] < 2).sum())}")
if V:
    for r in sorted(rows, key=lambda r: (r[1], r[2], r[3])):
        if r[0] == "物" or "-a" in sys.argv: print("  ", r[0], r[1], r[2], f"ep{r[3]}", "done" if r[4] else "----", f"物の見当の誤差 {r[5]:.1f}({r[10][0]:+.1f},{r[10][1]:+.1f}) 寄せ残し {r[6]:.1f} 置き場の見当の誤差 {r[7]:.1f}({r[11][0]:+.1f},{r[11][1]:+.1f}) → 離す直前の和 {r[8]:.1f} 終わり {r[9]:.1f}cm")

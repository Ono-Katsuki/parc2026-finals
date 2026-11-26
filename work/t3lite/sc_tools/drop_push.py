#!/usr/bin/env python3
"""置き場が物(皿・椀・盆…)の回で、離したときの落差(離し始めの物の高さ − 終わりの高さ)と、置き場の物が動いた量を並べる(11/23・再生の記録だけ)。
   離し始め = 物が 3cm 上がったあと、指の幅が初めて増え始めた step。離さず終わった回(閉じたまま当たって done)は「押しつけ」。
   usage: drop_push.py <版> <組_k …> [-v]"""
import json, sys, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; R = []
for sk in a[1:]:
    D = json.load(open(P + f"dest_{sk}.json")) if os.path.exists(P + f"dest_{sk}.json") else {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l)
        if r["task"] not in D: continue
        dn = D[r["task"]]["goal"][0][1]; S = dict(r.get("ser") or {}); S.update(r.get("oser") or {})
        if dn not in S: continue
        gw = np.array(r["gw"]); z = np.array(r["op"])[:, 2]; up = np.where(z - z[0] > .03)[0]
        if len(up) == 0: continue
        hold = float(np.median(gw[up[0]:up[0] + 10])); op = [t for t in range(up[0] + 1, len(gw)) if gw[t] > hold + .002 and gw[t] > gw[t - 1]]
        mv = np.array(S[dn]) * 1000; tm = int(np.argmax(mv > 1.0)) if mv.max() > 1.0 else -1
        if op: t0 = op[0]; drop = float(z[t0] - z[-1]); md = "空中" if drop > .005 else "押しつけ"
        else: t0 = len(gw) - 1; drop = 0.; md = "押しつけ(離さず)"
        R.append(dict(sk=sk, task=r["task"], ep=r["ep"], done=r["done"], md=md, drop=drop, t0=t0, mv=float(mv.max()), tm=tm, n=len(gw), vz=float(z[t0] - z[max(0, t0 - 3)]) / 3))
for nm, f in (("空中", lambda x: x["md"] == "空中"), ("押しつけ", lambda x: x["md"] != "空中")):
    L = [x for x in R if f(x)]
    if L: print(f"{ver} 置き場 = 物・{nm} {len(L)} 本(done {sum(x['done'] for x in L)})| 落差 中央 {100 * np.median([x['drop'] for x in L]):.1f}cm | 置き場の物の動き 中央 {np.median([x['mv'] for x in L]):.1f}mm・1mm 超 {sum(x['mv'] > 1 for x in L)} 本・0.3mm 超 {sum(x['mv'] > .3 for x in L)} 本")
A = [x for x in R if x["md"] == "空中"]
for lo, hi in ((0, .02), (.02, .035), (.035, .05), (.05, 1)):
    L = [x for x in A if lo <= x["drop"] < hi]
    if L: print(f"   落差 {100 * lo:.1f}〜{100 * hi:.1f}cm: {len(L)} 本・1mm 超 {sum(x['mv'] > 1 for x in L)}・動き 中央 {np.median([x['mv'] for x in L]):.2f}mm・最大 {max(x['mv'] for x in L):.1f}mm")
if V:
    for x in sorted(R, key=lambda x: (x["md"], -x["mv"])): print(f"   {x['md']:8s} {x['sk']} {x['task'][:48]:48s} ep{x['ep']} {'done' if x['done'] else '----'} 離し始め t={x['t0']}/{x['n']} 落差 {100 * x['drop']:4.1f}cm 降りる速さ {100 * x['vz']:+.2f}cm/step 置き場の物 {x['mv']:5.1f}mm(1mm 超 t={x['tm']})")

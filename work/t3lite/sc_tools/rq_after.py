#!/usr/bin/env python3
"""聞き直し(nrq が増えた step)の後に何が起きたかを、サーバの記録(dbg)と再生(rp)から 1 回 1 行で出す(11/23)。
   出す数: 聞き直しの t・物の見当の水平の誤差(前 → 後)・その後に手が物へ最も近づいた水平距離と t・その後の物の上がりの最大・終わりの held。
   -t <課題の一部> <ep> を付けると、その回を刻み 8 step で並べる。
   usage: rq_after.py <版> <組_k …> [-t <課題の一部> <ep>]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = sys.argv[1:]; T = None
if "-t" in a: i = a.index("-t"); T = (a[i + 1], int(a[i + 2])); a = a[:i]
ver = a[0]
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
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
        op = np.array(r["op"]); n = len(op); f = lambda d: op[min(d["t"], n - 1)]
        if T:
            if T[0] not in j["task"] or j["ep"] != T[1]: continue
            print(sk, j["task"][:60], f"ep{j['ep']}", "done" if j["done"] else "----", j["steps"])
            for d in E[::8]:
                tr = f(d); e = np.array(d["e"][:3]); est = e + np.array(d["r0"][:3])
                print(f"   t={d['t']:3d} nrq={d['nrq']} held={int(d['held'])} g={d['g']:+.1f} w={d['w'] * 1000:4.1f} 手 z {e[2]:.3f} 手−物(本当)水平 {100 * np.hypot(*(e - tr)[:2]):5.1f}cm 縦 {100 * (e[2] - tr[2]):+5.1f}cm | 見当の誤差 水平 {100 * np.hypot(*(est - tr)[:2]):5.1f}cm 縦 {100 * (est[2] - tr[2]):+5.1f}cm | 物の上がり {100 * (tr[2] - op[0][2]):+5.1f}cm")
            continue
        ks = [k for k in range(1, len(E)) if E[k]["nrq"] > E[k - 1]["nrq"]]
        if not ks: continue
        k = ks[0]; A = E[k - 1]; D = E[k]; ea = np.array(A["e"][:3]) + np.array(A["r0"][:3]); eb = np.array(D["e"][:3]) + np.array(D["r0"][:3]); tr = f(D)
        hd = [(float(np.hypot(*(np.array(d["e"][:2]) - f(d)[:2]))), d["t"]) for d in E[k:]]; m = min(hd)
        lift = max(float(f(d)[2] - tr[2]) for d in E[k:])
        print(sk, j["task"][:44], f"ep{j['ep']}", "done" if j["done"] else "----", j["steps"], f"| 聞き直し t={D['t']} 見当の誤差 {100 * np.hypot(*(ea - tr)[:2]):.1f} → {100 * np.hypot(*(eb - tr)[:2]):.1f}cm | その後 手−物の最小 {100 * m[0]:.1f}cm(t={m[1]})・物の上がり最大 {100 * lift:+.1f}cm・持った step {sum(1 for d in E[k:] if d['held'])}")

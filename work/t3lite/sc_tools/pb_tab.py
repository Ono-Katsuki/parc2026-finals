#!/usr/bin/env python3
"""探針 pb(work/t3lite/pb_patch.py)の記録を読む(11/23・sim は回さない)。
   「置き場の真上(水平のずれの読み 4cm 未満)で、離してよい高さ(クランプの前の 物 − 置き場 oz ≤ 7.5cm)まで降りているのに、頭の指の出力が閉じ(g > 0)のまま」の step を粘りと呼び、
   その step で入力を 1 つ変えたら指の出力が開き(< 0)に変わるかを、変え方ごとに数える。
   usage: pb_tab.py <版> <組_k …> [-v <課題の一部> <ep>](-v: その回の粘りの前後を 1 行ずつ)"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = sys.argv[1:]; V = None
if "-v" in a: i = a.index("-v"); V = (a[i + 1], int(a[i + 2])); a = a[:i]
ver = a[0]; KS = ["k3.5", "k2", "k1", "k0", "lf0", "lfm", "m0", "k2m0", "k2lf0"]
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    tot = {k: 0 for k in KS}; nst = 0; nep = 0; chk = []
    print(f"{ver} {sk}: {len(eps)} 本")
    for j, E in zip(J, eps):
        zg = None; up = False; st = []
        for d in E:
            if not d["held"]: zg = None if d["w"] > .03 else zg; continue
            if zg is None: zg = d["e"][2]
            if d["e"][2] - zg > .03: up = True
            pb = d.get("pb")
            if not pb: continue
            chk.append(abs(pb["b"][1] - d["g"]) if abs(d["g"]) < 1 else 0.0)
            if up and pb["oz"] <= .075 and pb["b"][1] > 0 and float(np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1])) < .04: st.append(d)   # 置き場の真上(水平 4cm 以内)だけ。掴んだ直後(置き場から遠い)は数えない
        if st:
            nep += 1; nst += len(st); fl = {k: sum(1 for d in st if d["pb"][k][1] < 0) for k in KS}
            for k in KS: tot[k] += fl[k]
            dd = np.median([d["pb"]["dd"] for d in st]) * 100
            print(f"  {str(j.get('task'))[:46]:46s} ep{j.get('ep')} {'done' if j.get('done') else '----'}{'衝' if j.get('collided') else '  '} {j.get('steps'):3d} | 粘り {len(st):3d} step(t={st[0]['t']}〜{st[-1]['t']})段差 {dd:+.1f} | 開きに変わる: " + " ".join(f"{k} {fl[k]}" for k in KS))
        if V and V[0] in str(j.get("task")) and int(j.get("ep")) == V[1]:
            for d in E:
                pb = d.get("pb")
                if not pb or not (st and st[0]["t"] - 12 <= d["t"] <= st[-1]["t"] + 2) or d["t"] % 2: continue
                mm = float(np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1])) * 100
                print(f"      t={d['t']:3d} oz {pb['oz'] * 100:+5.1f} 段差 {pb['dd'] * 100:+5.1f} lf {d['lf']:+5.1f} ずれ {mm:4.1f} | 上下・指  b {pb['b'][0]:+.2f} {pb['b'][1]:+.2f} | " + " ".join(f"{k} {pb[k][0]:+.2f} {pb[k][1]:+.2f}" for k in KS))
    print(f"  合計: 粘りのある回 {nep} 本・{nst} step | 開きに変わる step: " + " ".join(f"{k} {tot[k]}" for k in KS) + f" | 検算(b と記録の g の差の最大) {max(chk) if chk else 0:.3f}")

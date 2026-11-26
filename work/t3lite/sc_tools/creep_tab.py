#!/usr/bin/env python3
"""「離す境目で這う」回を数える(11/23・T3_DBG の記録だけ。探針なしの版でも使える)。
   這い = 持って上がったあと・水平のずれの読み < 4cm・頭の見る 物 − 置き場 の高さ(クランプ後 r0z − r1z)≤ 7.5cm・指の出力 > 0 の step。
   段差が 4.5cm を超える回は下限(ZL + 3cm)が 7.5cm より上なので数に入らない(全速で当てる着地の側)。
   usage: creep_tab.py <版> <組_k …> [-v](-v: 這い 8 step 以上の回を 1 行ずつ)"""
import sys, numpy as np
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; T = [0, 0, 0, 0, 0, 0]
for sk in a[1:]:
    n = ok = c8 = c8ok = 0; sts = 0; rows = []
    for j, E in L.eps(ver, sk):
        zg = None; up = False; st = []; s = bool(j["done"] and not j["collided"]); n += 1; ok += s
        for d in E:
            if not d["held"]: zg = None if d["w"] > .03 else zg; continue
            if zg is None: zg = d["e"][2]
            if d["e"][2] - zg > .03: up = True
            if up and d["r0"][2] - d["r1"][2] <= .075 and d["g"] > 0 and float(np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1])) < .04: st.append(d)
        if len(st) >= 8:
            c8 += 1; c8ok += s; sts += len(st) if s else 0
            mm = np.median([np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1]) for d in st]) * 100
            rows.append(f"  {str(j['task'])[:56]:56s} ep{j['ep']} {'done' if j['done'] else '----'}{'衝' if j['collided'] else '  '} {j['steps']:3d} | 這い {len(st):3d} step(t={st[0]['t']}〜{st[-1]['t']})見える高さ {np.median([d['r0'][2] - d['r1'][2] for d in st]) * 100:.1f} ずれ {mm:.1f} lf {np.median([d['lf'] for d in st]):+.1f}")
    print(f"{ver} {sk}: {n} 本(成功 {ok})| 這い 8 step 以上 {c8} 本(成功 {c8ok}・成功の回の這いの合計 {sts} step)")
    if V: print("\n".join(rows))
    for i, v in enumerate((n, ok, c8, c8ok, sts)): T[i] += v
print(f"合計: {T[0]} 本(成功 {T[1]})| 這い 8 step 以上 {T[2]} 本(成功 {T[3]}・成功の回の這い {T[4]} step = 成功 1 本あたり {T[4] / max(T[1], 1):.1f} step)")

#!/usr/bin/env python3
"""這い止め fp_patch.py の足跡を、記録だけから見積もる(11/23・sim は回さない): 掛け金 fps が立つ回と、立っている間に下限(ZL + 3cm)に張り付いている step の数。
   ZL は記録に無いので「持っている間の 物の高さ(r0z + ez)の最小 − 3cm」で代える(下限に一度でも張り付いた回では正しい。張り付かない回は fp で何も変わらないので数に入らない)。
   usage: fp_foot.py <版> <組_k …> [-v]"""
import sys, json, numpy as np
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; T = [0, 0, 0, 0, 0]
for sk in a[1:]:
    n = nl = nb = sb = ok = 0; rows = []
    for j, E in L.eps(ver, sk):
        n += 1; s = bool(j["done"] and not j["collided"]); H = [d for d in E if d["held"]]
        if len(H) < 5: continue
        zl = min(d["r0"][2] + d["e"][2] for d in H) - .03; hn = 0; fpl = fps = False; b = 0; first = None
        for d in E:
            if not d["held"]: hn = 0; fpl = fps = False; continue
            hn += 1; oz = d["r0"][2] + d["e"][2]; tz = d["e"][2] + d["r1"][2]
            fpl = fpl or (hn >= 3 and oz > zl + .0301)
            fps = fpl and (fps or (zl - tz <= .10 and oz <= tz + .14 and float(np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1])) < .04))
            if fps and first is None: first = d["t"]
            if fps and oz <= zl + .0301: b += 1
        if first is None: continue
        nl += 1
        if b >= 3:
            nb += 1; sb += b; ok += s
            rows.append(f"  {str(j['task'])[:52]:52s} ep{j['ep']} {'done' if j['done'] else '----'}{'衝' if j['collided'] else '  '} {j['steps']:3d} | 掛け金 t={first} 張り付き {b:3d} step")
    print(f"{ver} {sk}: {n} 本 | 掛け金が立つ {nl} 本 | うち下限に 3 step 以上張り付く {nb} 本(成功 {ok})・張り付き {sb} step")
    if V: print("\n".join(rows))
    for i, v in enumerate((n, nl, nb, sb, ok)): T[i] += v
print(f"合計: {T[0]} 本 | 掛け金 {T[1]} 本 | 張り付く {T[2]} 本(成功 {T[4]})・{T[3]} step")

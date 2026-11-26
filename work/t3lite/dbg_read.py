#!/usr/bin/env python3
"""★ 11/22 測定専用の書き出し(dbg_patch.py の jsonl)を 1 本ごとに読む: 聞き直しの step・その前後の見当(掴む点・置く点)・「終わり」の出力 dl の山・持っている区間。
   usage: dbg_read.py <jsonl> [課題名の一部]"""
import json, sys, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; K = sys.argv[2] if len(sys.argv) > 2 else ""
E = []; 
for r in R:
    if not E or r["t"] < E[-1][-1]["t"]: E.append([])
    E[-1].append(r)
for i, e in enumerate(E):
    if K not in e[0]["ins"]: continue
    print(f"--- 本 {i} 『{e[0]['ins']}』 step {e[-1]['t']} 聞き直し {e[-1]['nrq']} 回")
    pn = -1; hp = None; hs = 0
    for r in e:
        if r["nrq"] != pn: print(f"   t {r['t']:3d} 見当({r['nrq']}): 掴む {r['prior'][:3]} 置く {r['prior'][3:]} 手 {r['e']}"); pn = r["nrq"]
        if r["held"] != hp:
            if hp is not None: print(f"   t {hs:3d}-{r['t']:3d} {'持つ' if hp else '空'}", end="")
            hp = r["held"]; hs = r["t"]
        if r["dfire"]: print(f"\n   t {r['t']:3d} ★終わりが立った dl {r['dl']:.2f}", end="")
    d = np.array([r["dl"] if r["dl"] is not None else -9 for r in e]); print(f"\n   t {hs:3d}-終 {'持つ' if hp else '空'} | dl の最大 {d.max():.2f}(t {e[int(d.argmax())]['t']})・最後の 5 つ {np.round(d[-5:], 1).tolist()}・最後の r0 {e[-1]['r0']} r1 {e[-1]['r1']} w {e[-1]['w']}")

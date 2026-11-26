#!/usr/bin/env python3
"""流し直し(rp.sh の jsonl)から「動かした物のほかは何も 1mm 動かさない成功」を数え、動いた物・大きさ・どの段で動いたかを並べる。
   usage: rp_tab.py [-v] <版> <組_シャード…>      -v = 公式の成功なのに支えが動いた回を 1 行ずつ"""
import json, sys, os, numpy as np
D = "work/t3lite/fxh/"; V = "-v" in sys.argv; av = [a for a in sys.argv[1:] if a != "-v"]; nm = av[0]; TH = 1e-3
def phase(gw, t):
    g = np.asarray(gw); ev = []   # 指の動き始め: 閉じ始め(幅が .036 を下回り下がっている)・開き始め
    for i in range(1, len(g)):
        if g[i] < g[i - 1] - 5e-4 and (i < 2 or not g[i - 1] < g[i - 2] - 5e-4): ev.append((i, "c"))
        if g[i] > g[i - 1] + 5e-4 and (i < 2 or not g[i - 1] > g[i - 2] + 5e-4): ev.append((i, "o"))
    pre = [e for e in ev if e[0] <= t]; nx = [e for e in ev if e[0] > t]
    if not pre: return "接近" if not nx or nx[0][0] - t > 3 else "閉じ"
    i, k = pre[-1]
    if k == "c": return "閉じ" if t - i < 14 else ("置き" if nx and nx[0][1] == "o" and nx[0][0] - t <= 10 else "運び")
    return "離し" if t - i < 12 else "離した後"
tot = [0, 0, 0, 0]; ph = {}
for s in av[1:]:
    p = f"{D}rp_{nm}_{s}.jsonl"
    if not os.path.exists(p): print("無い", p); continue
    R = [json.loads(l) for l in open(p)]; c = [0, 0, 0, 0]
    for i, r in enumerate(R):
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); mx = {n: max(v) for n, v in ser.items() if v}
        man = {n for n, v in mx.items() if v > 0.05 and n in r["ooi"]}; oth = {n: v for n, v in mx.items() if n not in man and v > TH}
        ok = r["done"] and not r["collided"]; st = ok and not oth; c[0] += 1; c[1] += r["done"]; c[2] += ok; c[3] += st
        if r["done"] and oth:
            for n, v in oth.items():
                t1 = int(np.argmax(np.asarray(ser[n]) > TH)); f = phase(r["gw"], t1); ph[f] = ph.get(f, 0) + 1
                if V: print(f"  {s} ep{i:2d} {r['task'][:46]:46s} {'ok ' if ok else '衝d'}{r['steps']:3d} {n[:20]:20s}{'(関心物)' if n in r['ooi'] else '        '} {v*1000:6.1f}mm t{t1:3d} {f} 指 {r['gw'][t1]:.4f} 終わり {ser[n][-1]*1000:.1f}mm")
    print(f"{nm} {s}: {c[0]} 本 done {c[1]} 公式の成功 {c[2]} 厳しい成功 {c[3]}"); tot = [a + b for a, b in zip(tot, c)]
print(f"{nm} 合計: {tot[0]} 本 done {tot[1]} 公式の成功 {tot[2]} 厳しい成功 {tot[3]} | done の回で動いた物の段: {ph}")

#!/usr/bin/env python3
"""1 回ぶんの記録の、ある区間を 1 step ごとに全部の欄で出す。usage: dbg_win.py <名> <組_シャード> <回> <t0> <t1>"""
import json, sys
D = "work/t3lite/fxh/"; n, s, i, t0, t1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); E = []
for l in open(f"{D}rq_{n}_{s}.dbg.jsonl"):
    r = json.loads(l)
    if not E or r["t"] <= E[-1][-1]["t"]: E.append([])
    E[-1].append(r)
e = E[i]; print(n, s, i, e[0]["ins"], "長さ", len(e), "最初の t", e[0]["t"], "欄", sorted(e[0].keys()))
for r in e:
    if t0 <= r["t"] <= t1:
        f = lambda k: "[" + " ".join(f"{100 * x:+5.1f}" for x in r[k][:3]) + "]"
        print(f"t{r['t']:3d} e[{r['e'][0]:+.3f} {r['e'][1]:+.3f} {r['e'][2]:.3f}] w{r['w']:.4f} g{r['g']:+.2f} held{int(r['held'])} lf{r['lf']:+6.2f} hf{int(r['hf'])} r0{f('r0')} r1{f('r1')} dl{(r['dl'] if r['dl'] is not None else 0):+5.1f} ncl{r['ncl']} dsn{r['dsn']}" + (f" ry{r['ry']}" if r.get("ry") and r["ry"][0] else ""))

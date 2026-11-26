#!/usr/bin/env python3
"""記録つきの版ごとに、各回の「最初に記録された t」(1 = Qwen の答えが最初の /act の 8 秒以内に来た・2 以上 = 待ちの step があった)と結果を並べ、
   版の間で結果・step が違う回で最初の t が違うかを見る。usage: t0_tab.py <組_シャード> <名…>"""
import json, sys, os
D = "work/t3lite/fxh/"; s = sys.argv[1]; V = sys.argv[2:]; T = {}; R = {}
for n in V:
    p = f"{D}rq_{n}_{s}.dbg.jsonl"; q = f"{D}rq_{n}_{s}.json"
    if not (os.path.exists(p) and os.path.exists(q)): continue
    j = json.load(open(q)); j = j if isinstance(j, list) else j.get("episodes") or j.get("results"); E = []
    for l in open(p):
        r = json.loads(l)
        if not E or r["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    if len(E) != len(j): print("★ 合わない", n, len(E), len(j)); continue
    T[n] = [e[0]["t"] for e in E]; R[n] = j
V = [n for n in V if n in T]; print(s, "版:", V)
for n in V: print(f"  {n:18s} 最初の t の分布 {dict((k, T[n].count(k)) for k in sorted(set(T[n])))}")
f = lambda e: ("ok" if e["done"] and not e["collided"] else "衝d" if e["done"] else "衝" if e["collided"] else "--") + str(e["steps"])
for i in range(len(R[V[0]])):
    st = [R[n][i]["steps"] for n in V]; t0 = [T[n][i] for n in V]
    if max(st) - min(st) >= 10 or len(set(t0)) > 1: print(f"  ep{i:2d} {R[V[0]][i]['task'][:44]:44s} " + " | ".join(f"t{T[n][i]} {f(R[n][i])}" for n in V))

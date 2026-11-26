#!/usr/bin/env python3
"""聞き直し(学んだ「終わり」の発火)が 1 物体の課題で何をしているか: dbg の回ごとに 発火した step・nrq と、同じ回の kzp(聞き直しなし)の結果を並べる。
   usage: rq_fire.py <dbg 版> <組_k…> [-a = 発火の無い回も出す]"""
import json, sys, os
D = "work/t3lite/fxh/"; nm = sys.argv[1]; A = "-a" in sys.argv; tot = {}
f = lambda r: "  ?   " if r is None else (("ok " if r["done"] and not r["collided"] else ("衝d" if r["done"] else ("衝 " if r["collided"] else "-- "))) + f"{r['steps']:3d}")
for s in [a for a in sys.argv[2:] if a != "-a"]:
    R = json.load(open(f"{D}rq_{nm}_{s}.json")); kp = f"{D}rq_kzp_{s}.json"; K = {(r["task"], r["ep"]): r for r in json.load(open(kp))} if os.path.exists(kp) else {}
    E = []; cur = None
    for l in open(f"{D}rq_{nm}_{s}.dbg.jsonl"):
        d = json.loads(l)
        if d["t"] == 1: cur = []; E.append(cur)
        cur.append(d)
    if len(E) != len(R): print(s, "回の数が合わない", len(E), len(R)); continue
    for r, e in zip(R, E):
        fr = [d["t"] for d in e if d["dfire"]]; nq = max(d["nrq"] for d in e); k = K.get((r["task"], r["ep"])); two = (" and " in r["task"].replace("_", " ") and "two" not in r["task"]) or "two" in r["task"] or "both" in r["task"]
        g = "2物" if two else "1物"; c = tot.setdefault((s.split("_")[0], g, nq > 0), [0, 0, 0, 0, 0]); ok = r["done"] and not r["collided"]; kok = bool(k and k["done"] and not k["collided"])
        c[0] += 1; c[1] += ok; c[2] += kok; c[3] += bool(r["done"] and r["collided"]); c[4] += bool(k and k["done"] and k["collided"])
        if nq > 0 or A: print(f"  {s:9s} {g} {r['task'][:46]:46s} ep{r['ep']} 今 {f(r)} | kzp {f(k)} | nrq {nq} 発火 {fr[:6]}")
print("組・物の数・聞き直しの有無: 本数 / 今の成功 / kzp の成功 / 今の done で衝突 / kzp の done で衝突")
for k, v in sorted(tot.items()): print(f"  {k[0]:7s} {k[1]} 聞き直し {'あり' if k[2] else 'なし'}: {v[0]:3d} 本 今 {v[1]:3d} kzp {v[2]:3d} | 衝d 今 {v[3]} kzp {v[4]}")

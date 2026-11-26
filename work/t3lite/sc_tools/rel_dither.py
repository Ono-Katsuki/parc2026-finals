#!/usr/bin/env python3
"""離すときの迷い: 持っている(held)間に「開く」指令(g ≤ 0)が出たのに、5 step 以内に「閉じる」(g > 0)へ戻った回を数える。
   usage: rel_dither.py <記録つきの名> <組_シャード…>   出力: 回ごと(最初の戻りの t・戻りの回数・その後の step)と集計"""
import json, sys, os
D = "work/t3lite/fxh/"; n = sys.argv[1]; tot = {}
for s in sys.argv[2:]:
    p = f"{D}rq_{n}_{s}.dbg.jsonl"; q = f"{D}rq_{n}_{s}.json"
    if not (os.path.exists(p) and os.path.exists(q)): print("無い", s); continue
    j = json.load(open(q)); j = j if isinstance(j, list) else j.get("episodes") or j.get("results"); E = []
    for l in open(p):
        r = json.loads(l)
        if not E or r["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    if len(E) != len(j): print("★ 回数が合わない", s, len(E), len(j)); continue
    for i, (e, a) in enumerate(zip(E, j)):
        ab = []   # 開く指令が出た t のうち、5 step 以内に閉じるへ戻ったもの
        for k in range(1, len(e)):
            if e[k - 1]["held"] and e[k - 1]["g"] > 0 and e[k]["g"] <= 0:
                back = next((m for m in range(k + 1, min(k + 6, len(e))) if e[m]["g"] > 0), None)
                if back is not None: ab.append(e[k]["t"])
        res = "ok" if a["done"] and not a["collided"] else "衝d" if a["done"] else "衝" if a["collided"] else "--"
        key = "done" if a["done"] else "未 done"; tot.setdefault(key, [0, 0]); tot[key][1] += 1
        if ab:
            tot[key][0] += 1; lo = sum(1 for r in e if r["t"] >= ab[0] and 0 < r["g"] < 0.95)
            print(f"  {s} ep{i:2d} {a['task'][:50]:50s} {res}{a['steps']:4d} 戻り {len(ab)} 回(初 t={ab[0]})→ 終わりまで {a['steps'] - ab[0]} step・うち 0<g<0.95 が {lo}")
print(n, {k: f"{v[0]}/{v[1]}" for k, v in tot.items()})

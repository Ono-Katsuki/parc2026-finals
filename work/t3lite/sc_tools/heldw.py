#!/usr/bin/env python3
"""課題ごとに、指で持った(hf)ときの指 1 の幅を並べる(幅の広い物 = w ≥ .03 は .0396 の閾値までの余裕を見る)。 usage: heldw.py <版> <組_k…>"""
import json, sys, os, numpy as np, collections
nm = sys.argv[1]; D = "work/t3lite/fxh/"; T = collections.OrderedDict()
for s in sys.argv[2:]:
    if not os.path.exists(f"{D}rq_{nm}_{s}.dbg.jsonl"): continue
    J = json.load(open(f"{D}rq_{nm}_{s}.json")); E = []
    for l in (json.loads(x) for x in open(f"{D}rq_{nm}_{s}.dbg.jsonl")):
        if not E or (l["t"] <= E[-1][-1]["t"] and l["nrq"] <= E[-1][-1]["nrq"]): E.append([])
        E[-1].append(l)
    if len(E) != len(J): continue
    for e, r in zip(E, J):
        ws = [l["w"] for l in e if l["hf"] and l["g"] > 0]; h = [k for k, l in enumerate(e) if l["hf"] and l["g"] > 0]
        # 閉じてから 6 step 目の幅(持ち判定に依らない): 最初の閉じの指令から
        c = next((k for k, l in enumerate(e) if l["g"] > 0 and k > 5), None); w6 = e[min(c + 6, len(e) - 1)]["w"] if c is not None else None
        T.setdefault((s.split("_")[0], r["task"]), []).append((np.median(ws) if len(ws) >= 5 else None, w6, r["done"] and not r["collided"]))
for (s, t), v in T.items():
    a = [x[0] for x in v if x[0] is not None]; b = [x[1] for x in v if x[1] is not None]
    if a and np.median(a) >= .03 or (b and np.median(b) >= .03): print(f"  {s:7s} {t[:62]:62s} 成功 {sum(x[2] for x in v)}/{len(v)} | 持った幅 {' '.join(f'{x * 1000:.1f}' for x in a)} | 閉じて 6 step 後 {' '.join(f'{x * 1000:.1f}' for x in b)}")

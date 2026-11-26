#!/usr/bin/env python3
"""縁の寄せ(cn)の 1 回目の閉じの寄せの量 |rc| と、厳しい成功の入れ替わり(基準 → cn)を 1 本ずつ並べる(11/23・記録だけ)。
   厳しい成功 = rp_tab.py と同じ(done・衝突なし・動かす物のほかは 1mm 超動かさない)。
   usage: rc_strict.py <基準の版> <cn の版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; TH = .001
def strict(r):
    ser = dict(r.get("oser", {})); ser.update(r["ser"]); mx = {n: max(v) for n, v in ser.items() if v}
    man = {n for n, v in mx.items() if v > 0.05 and n in r["ooi"]}; oth = {n: v for n, v in mx.items() if n not in man and v > TH}
    return bool(r["done"] and not r["collided"] and not oth), (max(oth.values()) * 1000 if oth else 0.0)
def eps(ver, sk):
    E = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: E.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: E.append(cur)
    return E
B = {}
for sk in a[2:]:
    A = [json.loads(l) for l in open(P + f"rp_{a[0]}_{sk}.jsonl")]; C = [json.loads(l) for l in open(P + f"rp_{a[1]}_{sk}.jsonl")]; E = eps(a[1], sk)
    for i, (x, y) in enumerate(zip(A, C)):
        rc = [d for d in E[i] if d.get("rc")]; r1 = [abs(d["rc"]) * 1000 for d in rc if (d.get("nrq") or 0) == 0]; m = max(r1) if r1 else 0.0
        sx, ox = strict(x); sy, oy = strict(y); k = "0" if m == 0 else "<8" if m < 8 else "8-15" if m < 15 else "15-25" if m < 25 else "25+"
        b = B.setdefault(k, [0, 0, 0, 0, 0]); b[0] += 1; b[1] += (sy and not sx); b[2] += (sx and not sy); b[3] += (sx and sy); b[4] += (not sx and not sy)
        if V and sx != sy: print(f"  {sk} ep{i:2d} {x['task'][:48]:48s} |rc|1 回目 {m:5.1f}mm | 基準 {'厳○' if sx else '厳×'} {x['steps']} 他 {ox:.1f}mm → {'厳○' if sy else '厳×'} {y['steps']} 他 {oy:.1f}mm")
print("1 回目の閉じの |rc| の帯: 本数 / 得 / 失 / 両方○ / 両方×")
for k in ("0", "<8", "8-15", "15-25", "25+"):
    if k in B: print(f"  {k:6s} {B[k]}")

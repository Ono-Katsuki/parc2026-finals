#!/usr/bin/env python3
"""物が 3cm 上がらなかった回を分ける(11/23・通しの結果 json + dbg だけ。再生は要らない)。
   型: 遠い(手 − 物の最小 > 6cm)/ 寄ったが閉じず / 閉じたが空(閉じた回数 ≥ 1・物は 2cm 未満しか動かず)/ 閉じて物を動かした(2cm 以上・上がらず)。
   usage: nolift_tab.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
from collections import Counter, defaultdict
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; C = Counter(); rows = []; n = 0; T = defaultdict(list)
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for j, E in zip(J, eps):
        n += 1
        if j["done"] or (j.get("obj_lift_max") or 0) > .03: continue
        g = [d["g"] for d in E]; ncl = sum(1 for i in range(1, len(g)) if g[i] > 0 and g[i - 1] <= 0); nrq = E[-1]["nrq"]; em = j.get("ee_to_obj_min") or 9; mv = j.get("obj_moved") or 0
        k = "遠い(手 − 物 > 6cm)" if em > .06 else "寄ったが閉じず" if ncl == 0 else "閉じて物を動かした(上がらず)" if mv > .02 else "閉じたが空"
        C[k] += 1; T[k].append(j["task"][:34]); rows.append((sk, j["task"][:50], j["ep"], k, f"手 − 物 最小 {100 * em:.1f}cm 物の動き {100 * mv:.1f}cm 上がり {100 * (j.get('obj_lift_max') or 0):.1f}cm 閉じた回数 {ncl} 聞き直し {nrq} 衝突 {bool(j['collided'])}"))
print(ver, "全", n, "本のうち 上がらず", sum(C.values()), "本:", dict(C))
for k, v in T.items(): print("  ", k, dict(Counter(v).most_common(8)))
if V:
    for r in sorted(rows, key=lambda r: (r[3], r[0], r[1])): print("  ", *r)

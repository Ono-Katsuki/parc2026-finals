#!/usr/bin/env python3
"""今夜の版(1 step ごとの記録つきの写し)で、聞き直し(nrq)・回す網(ry)が点いた回と、聞き直しなしの版(kzs15s)の同じ回の step を並べる。
   usage: rq_cost.py <記録つきの名> <相手の名> <組…>"""
import json, sys, os, statistics as st
D = "work/t3lite/fxh/"; A, B = sys.argv[1], sys.argv[2]
def load(n, s):
    for p in (f"{D}rq_{n}_{s}.json", f"{D}{n}_{s}.json"):
        if os.path.exists(p):
            j = json.load(open(p)); return j if isinstance(j, list) else j.get("episodes") or j.get("results")
    return None
rows = []
for s in sys.argv[3:]:
    ja, jb = load(A, s), load(B, s); p = f"{D}rq_{A}_{s}.dbg.jsonl"
    if ja is None or not os.path.exists(p): print("無い", s); continue
    eps = []
    for l in open(p):
        r = json.loads(l)
        if r["t"] == 1: eps.append([])
        eps[-1].append(r)
    if len(eps) != len(ja): print("★ 回数が合わない", s, len(eps), len(ja)); continue
    for i, (e, a) in enumerate(zip(eps, ja)):
        nrq = e[-1]["nrq"]; t1 = next((r["t"] for r in e if r["nrq"] >= 1), None); ry = any(r["ry"][0] for r in e)
        b = jb[i] if jb and i < len(jb) else None
        rows.append((s, i, a["task"][:58], nrq, t1, ry, a["done"], a["collided"], a["steps"], (b["done"], b["collided"], b["steps"]) if b else None))
ok = lambda d, c: d and not c
for lab, f in (("聞き直し 0 回", lambda r: r[3] == 0), ("聞き直し 1 回以上", lambda r: r[3] >= 1)):
    v = [r for r in rows if f(r)]; s_ = [r for r in v if ok(r[6], r[7])]; bd = [r for r in v if r[9] and r[6] and r[9][0]]
    df = [r[8] - r[9][2] for r in bd]
    print(f"{lab}: {len(v)} 本・成功 {len(s_)}・done だが衝突 {sum(1 for r in v if r[6] and r[7])} | 相手も done {len(bd)} 本の step 差 中央 {st.median(df) if df else '-'} 平均 {sum(df) / len(df) if df else 0:+.1f} ≥+15: {sum(1 for x in df if x >= 15)}")
print("--- 聞き直しが done の前に点いた回(done の回だけ)")
for r in rows:
    if r[3] >= 1 and r[6]: print(f"  {r[0]} ep{r[1]:2d} {r[2]:58s} 聞き直し {r[3]} 回(初 t={r[4]}) {'ok' if ok(r[6], r[7]) else '衝d'} {r[8]} | 相手 {('ok' if ok(r[9][0], r[9][1]) else '衝d' if r[9][0] else '--') + ' ' + str(r[9][2]) if r[9] else '-'}")
print("--- 回す網が点いた回")
for r in rows:
    if r[5]: print(f"  {r[0]} ep{r[1]:2d} {r[2]:58s} {'ok' if ok(r[6], r[7]) else '衝d' if r[6] else '--'} {r[8]} | 相手 {('ok' if ok(r[9][0], r[9][1]) else '衝d' if r[9][0] else '--') + ' ' + str(r[9][2]) if r[9] else '-'}")

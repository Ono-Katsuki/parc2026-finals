#!/usr/bin/env python3
"""1 step ごとの記録から 1 回ぶんを取り出して 2 つの版を並べる。usage: dbg_ep.py <名A> <名B> <組_シャード> <回> [刻み=8]"""
import json, sys
D = "work/t3lite/fxh/"
def eps(n, s):
    E = []
    for l in open(f"{D}rq_{n}_{s}.dbg.jsonl"):
        r = json.loads(l)
        if not E or r["t"] <= E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    return E
A, B, s, i = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); K = int(sys.argv[5]) if len(sys.argv) > 5 else 8
a, b = eps(A, s)[i], eps(B, s)[i]; print(a[0]["ins"], "| 長さ", len(a), len(b), "| 最初の t", a[0]["t"], b[0]["t"])
print("prior A", a[0].get("prior"), "\nprior B", b[0].get("prior"))
fm = lambda r: f"t{r['t']:3d} e{[round(x, 2) for x in r['e']]} w{r['w']:.3f} g{r['g']:+.1f} held{int(r['held'])} lf{r['lf']:+.2f} hf{int(r['hf'])} nrq{r['nrq']} dl{r['dl']:+.1f} ncl{r['ncl']}" if r else "-"
da = {r["t"]: r for r in a}; db = {r["t"]: r for r in b}
ch = lambda d: [(r["t"], k, r[k]) for k in ("held",) for r in d if 0]
for nm, d in (("A", a), ("B", b)):
    ev = []; p = None
    for r in d:
        cur = (r["held"], r["g"] > 0, r["nrq"], tuple(round(x, 2) for x in r.get("prior", [])[:6]))
        if p is not None and cur != p: ev.append(f"t{r['t']}: held{int(cur[0])} 閉{int(cur[1])} nrq{cur[2]}" + (f" prior→{cur[3]}" if cur[3] != p[3] else ""))
        p = cur
    print(nm, "の切り替わり:", "; ".join(ev)[:900])
for t in range(1, max(len(a), len(b)) + 2, K): print(" A", fm(da.get(t)), "\n B", fm(db.get(t)))

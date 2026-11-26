#!/usr/bin/env python3
"""★ 11/20 通しの T3_DBG(RESET / REQ の行)を本(課題・ep)に割り付けて、指定の相手との勝ち負けの本だけ REQ を並べる。
   usage: dbg_ep.py <A の名前(相手)> <B の名前(dbg のある方)>   RESET t N = 直前の本の長さ"""
import json, sys, glob, re
def rows(n, k):
    r = json.load(open(f"work/t3lite/fxh/{n}_{k}.json")); r = r if isinstance(r, list) else r.get("rows", r.get("episodes", r)); c = {}; R = []
    for e in r: i = c.get(e["task"], 0); c[e["task"]] = i + 1; R.append(((e["task"], e.get("episode", i)), e))
    return R
ok = lambda e: bool(e["done"] and not e["collided"])
for k in (0, 1):
    A = dict(rows(sys.argv[1], k)); B = rows(sys.argv[2], k); L = open(f"work/t3lite/fxh/{sys.argv[2]}_{k}.dbg").read().split("\n"); eps = [[]]; 
    cur = []; eps = []; prev = ''
    for l in L:
        if l.startswith("RESET"):
            n = int(l.split()[2])
            if cur and prev.startswith("REQ") and int(prev.split()[2]) == n: prev = l; continue   # 聞き直しの中の reset(本の境目でない)
            if n > 0: eps.append((n, cur)); cur = []
        elif l.strip(): cur.append(l)
        prev = l
    eps.append((None, cur)); bad = sum(1 for i, (key, e) in enumerate(B) if i < len(eps) and eps[i][0] not in (None, e["steps"])); eps = [q for _, q in eps]
    print("  長さの食い違い", bad)
    n_req = sum(bool(e) for e in eps[:len(B)]); print(f"シャード {k}: 本 {len(B)}・dbg の本 {len(eps)}・REQ のあった本 {n_req}")
    for i, (key, e) in enumerate(B):
        a = A.get(key); q = eps[i] if i < len(eps) else []
        tag = "得" if a and ok(e) and not ok(a) else "失" if a and ok(a) and not ok(e) else ("両成功" if ok(e) else "両失敗")
        if q or tag in ("得", "失"): print(f"  {tag} {key[0][:58]} ep{key[1]} A {(a['done'], a['collided'], a['steps']) if a else None} B {(e['done'], e['collided'], e['steps'])}"); [print("      ", x[:150]) for x in q]

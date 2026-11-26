#!/usr/bin/env python3
"""通し評価 2 つを本ごと(課題・ep)に突き合わせる。usage: pairwl.py <A の名前> <B の名前>  (fxh/<名前>_{0,1}.json)。成功 = done かつ 衝突なし"""
import json, sys, glob
def load(n):
    R = {}
    for p in sorted(glob.glob(f"work/t3lite/fxh/{n}_?.json")):
        r = json.load(open(p)); r = r if isinstance(r, list) else r.get("rows", r.get("episodes", r)); c = {}
        for e in r: k = c.get(e["task"], 0); c[e["task"]] = k + 1; R[(e["task"], e.get("episode", k))] = e
    return R
A, B = load(sys.argv[1]), load(sys.argv[2]); ks = sorted(set(A) & set(B)); ok = lambda e: bool(e["done"] and not e["collided"])
w = [k for k in ks if ok(B[k]) and not ok(A[k])]; l = [k for k in ks if ok(A[k]) and not ok(B[k])]
print(f"{sys.argv[1]} {sum(ok(A[k]) for k in ks)} → {sys.argv[2]} {sum(ok(B[k]) for k in ks)} / {len(ks)}(done {sum(bool(A[k]['done']) for k in ks)} → {sum(bool(B[k]['done']) for k in ks)}・衝突 {sum(bool(A[k]['collided']) for k in ks)} → {sum(bool(B[k]['collided']) for k in ks)})得 {len(w)} 失 {len(l)}")
for t, ks_ in (("得", w), ("失", l)):
    for k in ks_: print(" ", t, k[0][:70], k[1], "A", (A[k]["done"], A[k]["collided"], A[k]["steps"]), "B", (B[k]["done"], B[k]["collided"], B[k]["steps"]))

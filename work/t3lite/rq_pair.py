#!/usr/bin/env python3
"""★ 11/22 同じ日に測った 2 版を本ごとに対にする(成否の得失・両成功の step)。usage: rq_pair.py <版A> <版B> <組_シャード> [...]  (fxh/rq_<版>_<組_k>.json)"""
import json, os, sys
ok = lambda r: r["done"] and not r["collided"]; F = "work/t3lite/fxh/"; va, vb = sys.argv[1:3]
for s in sys.argv[3:]:
    fa, fb = F + f"rq_{va}_{s}.json", F + f"rq_{vb}_{s}.json"
    if not all(os.path.exists(f[:-5] + ".out") and "合計" in open(f[:-5] + ".out", errors="ignore").read() for f in (fa, fb)): print(s, "まだ(終わりの行が無い)"); continue
    a = json.load(open(fa)); b = json.load(open(fb)); A = {(r["task"], r["ep"]): r for r in a}
    for r in b:
        q = A[(r["task"], r["ep"])]
        if ok(q) != ok(r): print("  得" if ok(r) else "  失", r["task"][:60], r["ep"], va, q["steps"], q["collided"], vb, r["steps"], r["collided"])
    both = [(A[(r["task"], r["ep"])]["steps"], r["steps"]) for r in b if ok(r) and ok(A[(r["task"], r["ep"])])]
    print(s, va, sum(map(ok, a)), vb, sum(map(ok, b)), "/", len(b), "両成功", len(both), "step 平均 %.1f %.1f" % (sum(x for x, _ in both) / max(len(both), 1), sum(y for _, y in both) / max(len(both), 1)), "違う本", sum(x != y for x, y in both))

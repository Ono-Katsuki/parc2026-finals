#!/usr/bin/env python3
"""1 本ぶんの起動時の答え(.xlog.ans の行。最初の 1 行は起動の試し打ちなので捨てる)を json の行と並べて出す。usage: ansrow.py <課題名の一部> <名_条件> [<名_条件> ...]"""
import json, sys
key = sys.argv[1]
for n in sys.argv[2:]:
    for k in (0, 1):
        try: R = json.load(open(f"/root/sim/out/{n}_{k}.json")); A = [l.rstrip("\n") for l in open(f"/root/sim/out/{n}_{k}.xlog.ans")][1:]
        except Exception as e: print("★", n, k, e); continue
        R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        if len(A) != len(R): print("★ 数が合わない", n, k, len(R), len(A))
        for r, a in zip(R, A):
            if key in r["task"]: print(f"{n} {r['task'][:44]} ep{r['ep']} done {int(bool(r['done']))} 衝突 {int(bool(r['collided']))} step {r['steps']} 物 {[round(v, 3) for v in (r.get('obj0') or [])[:3]]}\n     {a[:420]}")

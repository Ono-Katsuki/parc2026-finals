#!/usr/bin/env python3
"""衝突の本と残りの失敗を a・b で並べる。usage: coll.py <a> <b>"""
import sys, json, glob
a, b = sys.argv[1:3]; D = "/root/sim/out"
def ld(n):
    R = {}
    for f in sorted(glob.glob(f"{D}/{n}_?.json")):
        J = json.load(open(f)); J = J if isinstance(J, list) else J.get("rows", J.get("episodes", J)); c = {}
        for r in J: k = c.get(r["task"], 0); c[r["task"]] = k + 1; R[(r["task"], r.get("episode", k))] = r
    return R
A, B = ld(a), ld(b); K = sorted(set(A) & set(B))
f = lambda r: f"done {int(bool(r['done']))} 衝突 {int(bool(r['collided']))} step {r['steps']:3d} 持上 {r.get('obj_lift_max', 0)*100:5.1f}cm 置き先まで {r.get('obj_to_target', 0)*100:5.1f}cm"
print("== b で衝突の本")
for k in K:
    if B[k]["collided"]: print(f"  {k[0][:62]} ep{k[1]} | {f(A[k])} → {f(B[k])}")
print("== b で失敗(衝突なし)の本")
for k in K:
    if not B[k]["done"] and not B[k]["collided"]: print(f"  {k[0][:62]} ep{k[1]} | {f(A[k])} → {f(B[k])}")

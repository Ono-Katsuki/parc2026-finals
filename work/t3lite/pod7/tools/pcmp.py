#!/usr/bin/env python3
"""★ 11/20 Pod の通し 2 本(名前 a・b、out/<名>_{0,1}.json)を 1 本ごとに突き合わせる。usage: pcmp.py <a> <b> [置き場=/root/sim/out]
   出力: 成功数・得(a 失敗 → b 成功)・失・step 数の一致本数、得失の本の一覧(課題・ep・done/衝突/step)"""
import sys, json, glob
a, b = sys.argv[1:3]; D = sys.argv[3] if len(sys.argv) > 3 else "/root/sim/out"
def ld(n):
    R = {}
    for f in sorted(glob.glob(f"{D}/{n}_?.json")):
        J = json.load(open(f)); J = J if isinstance(J, list) else J.get("rows", J.get("episodes", J)); c = {}
        for r in J: k = c.get(r["task"], 0); c[r["task"]] = k + 1; R[(r["task"], r.get("episode", k))] = r
    return R
A, B = ld(a), ld(b); K = sorted(set(A) & set(B)); ok = lambda r: bool(r["done"] and not r["collided"])
w = [k for k in K if not ok(A[k]) and ok(B[k])]; l = [k for k in K if ok(A[k]) and not ok(B[k])]
print(f"{a} {sum(ok(A[k]) for k in K)} → {b} {sum(ok(B[k]) for k in K)} / {len(K)}(片方だけ {len(set(A) ^ set(B))})  得 {len(w)} 失 {len(l)}  step 一致 {sum(A[k]['steps'] == B[k]['steps'] for k in K)}  done {sum(bool(A[k]['done']) for k in K)} → {sum(bool(B[k]['done']) for k in K)}  衝突 {sum(bool(A[k]['collided']) for k in K)} → {sum(bool(B[k]['collided']) for k in K)}")
f = lambda r: f"done {int(bool(r['done']))} 衝突 {int(bool(r['collided']))} step {r['steps']}"
for t, ks in (("得", w), ("失", l)):
    for k in ks: print(f"  {t} {k[0][:70]} ep{k[1]} | {f(A[k])} → {f(B[k])}")

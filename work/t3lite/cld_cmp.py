#!/usr/bin/env python3
"""★ 11/21 本当の位置の先生(tyaw.py)の出力 jsonl を 2 つ対で比べる(同じ task・ep)。
   成功の得失と符号検定、両方成功の本の step・止まり(0.3cm/step 未満の割合と step 数)・手先 jerk(aj)・SPARC・経路(cpl)の平均と中央値、1 本ごとの step の差の分布。
   usage: cld_cmp.py <基準 jsonl> <新 jsonl> [--names A,B] [--list]   印 CLD_CMP_DONE"""
import json, sys
from math import comb

import numpy as np


def load(p):
    out = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); out[(r["task"], r["ep"])] = r
    return out


def main():
    A, B = load(sys.argv[1]), load(sys.argv[2]); names = ["基準", "新"]
    if "--names" in sys.argv: names = sys.argv[sys.argv.index("--names") + 1].split(",")
    ks = sorted(set(A) & set(B)); print(f"{names[0]} {len(A)} 本・{names[1]} {len(B)} 本・対 {len(ks)} 本")
    sa = sum(A[k]["ok"] for k in ks); sb = sum(B[k]["ok"] for k in ks)
    win = [k for k in ks if B[k]["ok"] and not A[k]["ok"]]; los = [k for k in ks if A[k]["ok"] and not B[k]["ok"]]
    n = len(win) + len(los); p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(len(win), len(los)) + 1)) / 2 ** n)
    print(f"成功 {names[0]} {sa}・{names[1]} {sb}  得 {len(win)} 失 {len(los)}(符号検定 p={p:.2f})  衝突 {sum(bool(A[k]['col']) for k in ks)} → {sum(bool(B[k]['col']) for k in ks)}  done {sum(A[k]['done'] for k in ks)} → {sum(B[k]['done'] for k in ks)}")
    for tag, kk in (("得", win), ("失", los)):
        for k in kk: print(f"  {tag} {k[0][:70]} ep{k[1]}  step {A[k]['steps']} → {B[k]['steps']}  衝突 {A[k]['col']} → {B[k]['col']}  持ち上げ {A[k]['lift']} → {B[k]['lift']}")
    bo = [k for k in ks if A[k]["ok"] and B[k]["ok"]]
    if not bo: print("CLD_CMP_DONE"); return
    print(f"両方成功 {len(bo)} 本:")
    for f, lab in (("steps", "step"), ("stillsteps", "止まりの step(0.3cm 未満)"), ("still", "止まりの割合"), ("aj", "手先 jerk"), ("sparc", "SPARC"), ("cpl", "経路 m")):
        g = (lambda r: r["still"] * r["steps"]) if f == "stillsteps" else (lambda r, f=f: r[f])
        a = np.array([g(A[k]) for k in bo], float); b = np.array([g(B[k]) for k in bo], float)
        print(f"  {lab}: 平均 {a.mean():.3f} → {b.mean():.3f}({100 * (b.mean() / a.mean() - 1):+.1f}%)  中央 {np.median(a):.3f} → {np.median(b):.3f}  新が小さい {int((b < a).sum())}・同じ {int((b == a).sum())}・大きい {int((b > a).sum())}")
    d = np.array([B[k]["steps"] - A[k]["steps"] for k in bo]); print(f"  step の差(新 − 基準): 中央 {np.median(d):+.0f}・10% {np.percentile(d, 10):+.0f}・90% {np.percentile(d, 90):+.0f}・最小 {d.min():+d}・最大 {d.max():+d}")
    if "--list" in sys.argv:
        for k in bo: print(f"    {k[0][:60]} ep{k[1]} step {A[k]['steps']} → {B[k]['steps']} aj {A[k]['aj']} → {B[k]['aj']} sparc {A[k]['sparc']} → {B[k]['sparc']}")
    print("CLD_CMP_DONE")


if __name__ == "__main__":
    main()

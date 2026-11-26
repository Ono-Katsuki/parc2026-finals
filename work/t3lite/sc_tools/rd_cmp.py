#!/usr/bin/env python3
"""読み手の対の比べ(11/23・記録だけ読む): 2 つの版の始めの step の 掴む所の見当(手 + r0)と置き場の見当(手 + r1)が、本当の物の位置 obj0・置き場 tgt0 から何 cm 外れているか(水平)を回ごとに並べる。
   usage: rd_cmp.py <旧版> <新版> <組_k …> [-a](既定は成否の入れ替わった回だけ・-a で全部。最後に全部の回の中央値と、課題ごとの中央値の差)"""
import json, sys, collections
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; ALL = "-a" in sys.argv
def load(ver, sk):
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); F = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt: F.append(r)
        pt = r["t"]
    assert len(F) == len(J), (len(F), len(J)); return {(j["task"], j["ep"]): (j, f) for j, f in zip(J, F)}
def err(j, f):
    e = np.array(f["e"][:2]); o = j.get("obj0"); t = j.get("tgt0")
    pk = float(np.hypot(*(e + np.array(f["r0"][:2]) - np.array(o[:2])))) * 100 if o else np.nan
    pl = float(np.hypot(*(e + np.array(f["r1"][:2]) - np.array(t[:2])))) * 100 if t else np.nan
    return pk, pl
T = collections.defaultdict(list)
for sk in a[2:]:
    A = load(a[0], sk); B = load(a[1], sk)
    for x in A:
        ja, fa = A[x]; jb, fb = B[x]; sa = ja["done"] and not ja["collided"]; sb = jb["done"] and not jb["collided"]; ea = err(ja, fa); eb = err(jb, fb)
        T[x[0]].append((ea, eb, sa, sb))
        if ALL or sa != sb: print(f"{'得' if sb and not sa else '失' if sa and not sb else '  '} {sk} {x[0][:50]:50s} ep{x[1]} | 掴む所 {ea[0]:5.1f} → {eb[0]:5.1f} | 置き場 {ea[1]:5.1f} → {eb[1]:5.1f}")
E = [v for vs in T.values() for v in vs]; m = lambda k, i: float(np.nanmedian([v[k][i] for v in E]))
print(f"全 {len(E)} 本の中央値[cm]: 掴む所 {m(0, 0):.1f} → {m(1, 0):.1f} | 置き場 {m(0, 1):.1f} → {m(1, 1):.1f}")
print("課題ごと(掴む所・置き場の中央値、旧 → 新、成功 旧 → 新)。差が 1.5cm 以上のものだけ:")
for k, vs in sorted(T.items()):
    f = lambda q, i: float(np.nanmedian([v[q][i] for v in vs])); d0 = f(1, 0) - f(0, 0); d1 = f(1, 1) - f(0, 1)
    if abs(d0) >= 1.5 or (not np.isnan(d1) and abs(d1) >= 1.5): print(f"  {k[:58]:58s} 掴む所 {f(0, 0):5.1f} → {f(1, 0):5.1f} | 置き場 {f(0, 1):5.1f} → {f(1, 1):5.1f} | 成功 {sum(v[2] for v in vs)} → {sum(v[3] for v in vs)} / {len(vs)}")

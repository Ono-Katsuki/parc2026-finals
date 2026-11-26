#!/usr/bin/env python3
"""cn(rc_patch)の寄せの大きさ rc を、閉じ始めごとに拾って、基準との結果の差と並べる(11/23・サーバの記録だけ)。
   閉じ始め = 自分の指令が開(g<0)から閉(g>0)へ変わる step(持っていない・幅 > .03)。その step の rc[mm]・rcn・網の読み v0[mm]。
   usage: rc_dist.py <基準の版> <cn の版> <組_k …> [-m <mm>](|rc| がこれ以上の閉じだけ 1 行ずつ出す。既定 15)"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; M = 15.0
if "-m" in sys.argv: M = float(sys.argv[sys.argv.index("-m") + 1]); a = [x for x in a if x != sys.argv[sys.argv.index("-m") + 1]]
def eps(v, sk):
    J = json.load(open(P + f"rq_{v}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps")); E = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{v}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: E.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: E.append(cur)
    return J, E
ok = lambda j: bool(j.get("done")) and not j.get("collided")
B = {}   # |rc| の帯 → [本数, 得, 失, 両方成功, 両方失敗]
for sk in a[2:]:
    J0, _ = eps(a[0], sk); J1, E1 = eps(a[1], sk); K0 = {(j["task"], j["ep"]): j for j in J0}
    for i, E in enumerate(E1):
        if i >= len(J1): break
        j1 = J1[i]; j0 = K0.get((j1["task"], j1["ep"]))
        if j0 is None: continue
        C = [d for p, d in zip(E, E[1:]) if p["g"] < 0 and d["g"] > 0 and not d["held"] and d["w"] > .03]
        mx = max([abs(d.get("rc") or 0) for d in C] or [0.0]) * 1000
        b = "0" if mx < .5 else "<5" if mx < 5 else "5-10" if mx < 10 else "10-15" if mx < 15 else "15-25" if mx < 25 else "25+"
        s = B.setdefault(b, [0, 0, 0, 0, 0]); s[0] += 1; a0, a1 = ok(j0), ok(j1); s[1 + (0 if a1 and not a0 else 1 if a0 and not a1 else 2 if a0 else 3)] += 1
        if mx >= M:
            c = "; ".join(f"t={d['t']} rc {1000 * (d.get('rc') or 0):+.1f} n{d.get('rcn')} v0 {1000 * (d.get('rcv') or [0])[0]:+.0f} q{d.get('nrq')}" for d in C[:4])
            g = lambda j: f"{'done' if j.get('done') else '----'}{'衝' if j.get('collided') else '  '}{j.get('steps'):4d}"
            print(f"  {sk} {j1['task'][:44]:44s} ep{j1['ep']} | {g(j0)} → {g(j1)} | {c}"[:240])
print("|rc| の最大[mm]の帯: 本数 / 得 / 失 / 両方成功 / 両方失敗")
for b in ("0", "<5", "5-10", "10-15", "15-25", "25+"):
    if b in B: print(f"  {b:6s} {B[b][0]:3d} / {B[b][1]} / {B[b][2]} / {B[b][3]} / {B[b][4]}")

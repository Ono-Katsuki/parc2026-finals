#!/usr/bin/env python3
"""閉じる間(1 回目の閉じ始め → 物が 5mm 上がるまで)に、掴む物が水平にどれだけ滑ったか・下や隣の物がどれだけ動いたかを、版ごとにまとめる(11/23・再生の記録だけ。sim は回さない)。
   閉じ始め・上がり始めの取り方は pick_push.py と同じ。数える物: 掴む物の水平の滑り[mm]、関心物でない物の動き(= 公式の衝突の量)、関心物の支えの動き(公式は外す)。
   ★ 11/23 06:00 注意: 閉じ始めは「指の幅 < .039」で取るので、幅の広い物(スープ缶は持っていても .038〜.039)では閉じ始めが運びの途中にずれ、滑りが 12〜14mm と出る(見かけ)。缶の課題の滑りは読まない。
   usage: close_slip.py <版a>[,<版b>] <組_k …> [-v](-v: 2 版のとき 1 本ずつ並べる)"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; vers = a[0].split(",")
def one(r):
    gw = np.array(r["gw"]); op = np.array(r["op"]); n = min(len(gw), len(op)); o = np.where(gw[:n] > .0395)[0]
    if len(o) == 0: return None
    c = np.where(gw[int(o[0]):n] < .039)[0]
    if len(c) == 0: return None
    tc = int(o[0]) + int(c[0]); up = np.where(op[:n, 2] - op[0, 2] > .005)[0]; up = up[up > tc]; tu = int(up[0]) if len(up) else n - 1; te = min(tu + 3, n - 1)
    slip = float(np.hypot(*(op[tu, :2] - op[tc, :2]))) * 1000
    non = max([max(v[:te + 1]) for k, v in r.get("ser", {}).items() if len(v)] or [0.0]) * 1000
    sup = max([max(v[:te + 1]) for k, v in r.get("oser", {}).items() if k != r["obj"] and len(v)] or [0.0]) * 1000
    return dict(tc=tc, tu=tu, slip=slip, non=non, sup=sup, lifted=len(up) > 0, done=r["done"], col=r["collided"], steps=r["steps"])
for sk in a[1:]:
    X = []
    for v in vers:
        d = {}
        for l in open(P + f"rp_{v}_{sk}.jsonl"):
            r = json.loads(l)
            if "task" in r: d[(r["task"], r["ep"])] = one(r)
        X.append(d)
    for v, d in zip(vers, X):
        L = [x for x in d.values() if x]; s = np.array([x["slip"] for x in L]); f = lambda k, th: sum(1 for x in L if x[k] > th)
        print(f"{v} {sk}: {len(d)} 本・閉じた {len(L)} | 掴む物の滑り 中央 {np.median(s):.1f}mm・3mm 超 {int((s > 3).sum())}・8mm 超 {int((s > 8).sum())} | 上がるまでに 関心物でない物 1mm 超 {f('non', 1.0)}・0.3mm 超 {f('non', .3)} | 関心物の支え 1mm 超 {f('sup', 1.0)}")
    if V and len(X) == 2:
        for k in X[0]:
            x, y = X[0][k], X[1].get(k); g = lambda z: "—" if not z else f"{'done' if z['done'] else '----'}{'衝' if z['col'] else '  '} {z['steps']:3d} 閉 t={z['tc']:3d} 滑り {z['slip']:5.1f} 他 {z['non']:5.2f} 支え {z['sup']:5.2f}"
            print(f"  {k[0][:52]:52s} ep{k[1]} | {g(x)} ‖ {g(y)}")

#!/usr/bin/env python3
"""関節が限界に当たっている回を数える(11/23・軌跡 npz と通しの json だけ。sim は回さない)。
   きっかけ: 配布の赤いマグ ep1 で、置き場の真上(手 x −27cm・z 67cm)で肘(関節 4)が限界 −3.07 rad に当たり、そこから降ろす間に指令 0 のまま手が外へ 2.4cm 流れた。
   限界(Panda): 関節 1・3・5・7 ±2.8973、2 ±1.7628、4 −3.0718〜−0.0698、6 −0.0175〜3.7525。「当たり」= 限界まで 0.01 rad 未満。
   出す数: 回ごとに 当たった関節・step 数・最初の step・その間の手の位置・指(閉じ = 持っている見込み)・当たっている間の手の水平の動き(水平の指令の合計と比べる)。
   usage: jlim_tab.py <版> <組 …>(組はシャードなし: off951 c951 u951 d951) [-v]"""
import json, sys, glob, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]
lo = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]); hi = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
T = dict(n=0, hit=0, ok=0, hok=0, held=0, heldok=0)
for st in a[1:]:
    R = {}
    for f in sorted(glob.glob(P + f"rq_{ver}_{st}_[0-9].json")):
        J = json.load(open(f)); J = J if isinstance(J, list) else J.get("rows", J.get("eps"))
        for j in J: R[(j["task"], int(j["ep"]))] = j
    n = hit = ok = hok = 0; rows = []
    for (task, ep), j in R.items():
        f = P + f"rq_{ver}_{st}_tj/{task}_ep{ep}.npz"
        if not os.path.exists(f): continue
        X = np.load(f)["traj"]; q = X[:, 7:14]; m = np.minimum(q - lo, hi - q); at = m < .01; s = bool(j["done"] and not j["collided"]); n += 1; ok += s
        if at.sum() < 3: continue
        hit += 1; hok += s; jj = ["%d%s" % (int(k) + 1, "下" if (q[at[:, k], k] - lo[k] < .01).mean() > .5 else "上") for k in np.where(at.sum(0) >= 3)[0]]; ts = np.where(at.any(1))[0]; t0, t1 = int(ts[0]), int(ts[-1])
        cl = X[ts, 20] > 0; held = cl.mean() > .5; T["held"] += held; T["heldok"] += held and s
        mv = (X[min(t1 + 1, len(X) - 1), :2] - X[t0, :2]) * 100; cm = X[t0:t1 + 1, 14:16].sum(0) * 1.35
        rows.append(f"  {task[:52]:52s} ep{ep} {'done' if j['done'] else '----'}{'衝' if j['collided'] else '  '} {j['steps']:3d} | 関節 {jj} {int(at.any(1).sum()):3d} step(t={t0}〜{t1})指 {'閉' if held else '開'} | 手 x {X[t0, 0] * 100:+.1f} y {X[t0, 1] * 100:+.1f} z {X[t0, 2] * 100:.1f} | 間の水平の動き {mv[0]:+.1f} {mv[1]:+.1f}cm(指令どおりなら {cm[0]:+.1f} {cm[1]:+.1f})")
    print(f"{ver} {st}: {n} 本(成功 {ok})| 関節の限界に 3 step 以上当たった回 {hit} 本(成功 {hok})| 当たらない回 {n - hit} 本(成功 {ok - hok})")
    if V: print("\n".join(rows))
    T["n"] += n; T["hit"] += hit; T["ok"] += ok; T["hok"] += hok
print(f"合計: {T['n']} 本(成功 {T['ok']})| 当たった回 {T['hit']} 本(成功 {T['hok']})うち指を閉じている間 {T['held']} 本(成功 {T['heldok']})| 当たらない回 {T['n'] - T['hit']} 本(成功 {T['ok'] - T['hok']})")

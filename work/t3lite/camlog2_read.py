"""★ 11/17 camlog2 の読み: 網の返した視点と本当の視点(cond)の誤差を角度の折り返し込みで測り、通しの成否(k_3/k_v)と突き合わせる"""
import json, numpy as np
w = lambda d: (d + 180) % 360 - 180
for n in ["3", "v"]:
    rows = []
    for k in (0, 1):
        L = [l.split() for l in open(f"work/t3lite/fxh/cl_{n}_{k}.txt")]; R = json.load(open(f"work/t3lite/fxh/cl_{n}_{k}.json")); F = json.load(open(f"work/t3lite/fxh/k_{n}_{k}.json"))
        L = L[len(L) - len(R):]; fk = {(r["task"], r["ep"]): r for r in F}
        for l, r in zip(L, R):
            c = [p for p in r["cond"].split("|") if p.startswith("v")]; tv = np.array([int(x) for x in c[0][1:].split("_")], float) if c else np.array([0, 0, 100, 0, 0.])
            pv = np.array([float(x) for x in l[1:6]]); f = fk[(r["task"], r["ep"])]
            e = np.abs([w(tv[0] - pv[0]), tv[1] - pv[1], tv[2] - pv[2], w(tv[3] - pv[3]), w(tv[4] - pv[4])])
            big = e[0] > 6 or e[1] > 1 or e[2] > 8 or e[3] > 3 or e[4] > 3
            rows.append((big, bool(f["done"] and not f["collided"]), bool(f["collided"]), (f.get("ee_to_obj_min") or 9) * 100, e, tv, pv, r["task"][:40]))
    B = np.array([r[0] for r in rows]); S = np.array([r[1] for r in rows]); E = np.array([r[4] for r in rows])
    print(f"{n}: {len(rows)} 本・誤差の中央(水平° 垂直° 距離 端1° 端2°) {np.median(E,0).round(1)}・平均 {E.mean(0).round(1)}")
    print(f"   大外し {B.sum()} 本(成功 {S[B].sum()}) / 合っている {(~B).sum()} 本(成功 {S[~B].sum()}、衝突 {sum(r[2] for r in rows if not r[0])}、寄れず>8cm {sum(1 for r in rows if not r[0] and not r[1] and not r[2] and r[3]>8)})")
    for r in [r for r in rows if r[0]][:8]: print("    外し", r[5].astype(int), r[6].astype(int), "成功" if r[1] else "失敗 %.0fcm" % r[3])

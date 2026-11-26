"""preheld.py の続き: 先走り(指が開いたまま・開く指令のまま『持っている』と読む)を 1 本ずつ。どちらの読みか(浮き lf / 指 hf)・そのときの手と読みの距離・その後。
usage: preheld2.py <名_条件> [<名_条件> ...]"""
import json, sys, numpy as np
for n in sys.argv[1:]:
    print("==", n); agg = {}
    for k in (0, 1):
        R = json.load(open(f"/root/sim/out/{n}_{k}.json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        eps, cur = [], None
        for l in open(f"/root/sim/out/{n}_{k}.xlog"):
            d = json.loads(l)
            if "reset" in d: cur = []; eps.append(cur)
            elif "x" in d and cur is not None: cur.append(d)
        eps = [e for e in eps if e]
        if len(eps) != len(R): print("★ 数が合わない", n, k); continue
        for r, e in zip(R, eps):
            ok = bool(r["done"]) and not r["collided"]
            for i in range(1, len(e)):
                x = e[i]["x"]
                if x[39] > .5 and x[32] > .5 and e[i - 1]["g"] < 0:
                    kind = "浮き" if x[30] > 0 else "指"; dxy = float(np.hypot(x[8], x[9])); dz = x[10]
                    nh = sum(1 for d in e[i:i + 40] if d["x"][39] > .5)
                    print("   %-50s ep %d %s t %3d %s 手と読みの水平 %4.1fcm 高さの差 %+5.1fcm 後 40 step の持ち %2d step  持上 %4.1fcm step %d" % (r["task"][:50], r["ep"], "成功" if ok else "失敗", e[i]["t"], kind, dxy * 100, dz * 100, nh, r["obj_lift_max"] * 100, r["steps"]))
                    a = agg.setdefault((kind, dz < -.03), [0, 0]); a[0] += 1; a[1] += ok
                    break
    for (kind, far), a in sorted(agg.items()): print("  計 %s・読みが手より 3cm 以上下 %s: %d 本 成功 %d" % (kind, "はい" if far else "いいえ", a[0], a[1]))

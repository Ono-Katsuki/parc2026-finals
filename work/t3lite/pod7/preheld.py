"""★ 11/20 「指が開いたまま、物に触れて『持っている』と読む」本を数える(本の掴みで見つけた型: 降りる途中で指が物の上に当たり 0.4mm 押される → 持ち 1 → 閉じながら上がって空振り)。
usage: preheld.py <名_条件> [<名_条件> ...]   x[39] 持ち・x[32] 指幅(>0.5 = 開き切り)・直前の指の指令が開く(g<0)のときを「先走り」と数える。課題ごとと、成功との関係を出す。"""
import json, sys, collections
for n in sys.argv[1:]:
    tot = collections.Counter(); per = collections.defaultdict(lambda: [0, 0, 0, 0]); first = []
    for k in (0, 1):
        try: R = json.load(open(f"/root/sim/out/{n}_{k}.json"))
        except Exception as ex: print("★", n, k, ex); continue
        R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        eps, cur = [], None
        for l in open(f"/root/sim/out/{n}_{k}.xlog"):
            d = json.loads(l)
            if "reset" in d: cur = []; eps.append(cur)
            elif "x" in d and cur is not None: cur.append(d)
        eps = [e for e in eps if e]
        if len(eps) != len(R): print("★ 数が合わない", n, k, len(R), len(eps)); continue
        for r, e in zip(R, eps):
            ok = bool(r["done"]) and not r["collided"]; pre = None; cl = None
            for i in range(1, len(e)):
                if cl is None and e[i]["g"] > 0: cl = e[i]["t"]
                if pre is None and e[i]["x"][39] > .5 and e[i]["x"][32] > .5 and e[i - 1]["g"] < 0: pre = e[i]["t"]
            fam = r["task"].split("SCENE")[0][2:] + r["task"].split("_", 3)[-1][:34]
            p = per[r["task"][2:58]]; p[0] += 1; p[1] += ok; p[2] += pre is not None; p[3] += (pre is not None and ok)
            tot[(pre is not None, ok)] += 1
            if pre is not None: first.append(pre)
    a, b, c, d = tot[(True, True)], tot[(True, False)], tot[(False, True)], tot[(False, False)]
    print(f"== {n}: 先走りあり {a + b} 本(成功 {a})/ なし {c + d} 本(成功 {c})  先走りの step 中央 {sorted(first)[len(first) // 2] if first else -1}")
    for t, p in sorted(per.items(), key=lambda v: -v[1][2]):
        if p[2]: print(f"   {t:56s} 本 {p[0]} 成功 {p[1]} 先走り {p[2]}(うち成功 {p[3]})")

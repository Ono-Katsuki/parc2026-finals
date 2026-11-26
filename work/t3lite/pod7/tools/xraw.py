"""1 本の頭の入力 x(40 次元)をそのまま並べる。usage: xraw.py <名_条件> <課題名の一部> <ep> <step> [<step> ...]"""
import json, sys
n, key, ep = sys.argv[1], sys.argv[2], int(sys.argv[3]); ts = [int(v) for v in sys.argv[4:]]
for k in (0, 1):
    R = json.load(open(f"/root/sim/out/{n}_{k}.json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
    eps, cur = [], None
    for l in open(f"/root/sim/out/{n}_{k}.xlog"):
        d = json.loads(l)
        if "reset" in d: cur = []; eps.append(cur)
        elif "x" in d and cur is not None: cur.append(d)
    eps = [e for e in eps if e]
    for r, e in zip(R, eps):
        if key not in r["task"] or r["ep"] != ep: continue
        for d in e:
            if d["t"] in ts: print(n, "t", d["t"], "g", d["g"], " ".join("%d:%+.3f" % (i, v) for i, v in enumerate(d["x"])))

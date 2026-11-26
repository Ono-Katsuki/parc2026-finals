"""1 本の「手先 z・掴む点の読み z(絶対)・最初の点 z・指」の時系列。usage: zser.py <名_条件> <課題名の一部> <ep> [最大 step]"""
import json, sys, glob, numpy as np
n, key, ep = sys.argv[1], sys.argv[2], int(sys.argv[3]); mx = int(sys.argv[4]) if len(sys.argv) > 4 else 110
for k in (0, 1):
    R = json.load(open(f"/root/sim/out/{n}_{k}.json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
    eps, cur = [], None
    for l in open(f"/root/sim/out/{n}_{k}.xlog"):
        d = json.loads(l)
        if "reset" in d: cur = []; eps.append(cur)
        elif "x" in d and cur is not None: cur.append(d)
    eps = [e for e in eps if e]
    if len(eps) != len(R): print("★ 数が合わない", k, len(R), len(eps)); continue
    for r, e in zip(R, eps):
        if key not in r["task"] or r["ep"] != ep: continue
        g = glob.glob(f"/root/sim/out/{n}_{k}_tj/*{r['task'][:60]}*_ep{r['ep']}.npz"); T = np.load(g[0])["traj"]; z0 = T[:, 2]
        print(n, r["task"][:50], "ep", ep, "done", r["done"], "step", r["steps"], "物 z", round((r.get("obj0") or [0, 0, 0])[2], 3))
        s = []
        for d in e:
            if d["t"] > mx: break
            ez = z0[min(d["t"] - 1, len(z0) - 1)]
            s.append(f"t{d['t']:3d} g{d['g']:+.0f} 手{ez:.3f} 読{ez + d['x'][10]:.3f} 初{ez + d['x'][25]:.3f}")
        for i in range(0, len(s), 4): print("   " + " | ".join(s[i:i + 4]))

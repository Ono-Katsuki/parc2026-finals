"""1 本の「手先 xyz・掴む点の読み(手先からの差 xyz)・最初の点(同)・状態 st[3:8]・指・持ち」の時系列(掴みの前後を並べて見る)。
usage: xser.py <名_条件> <課題名の一部> <ep> <始め step> <終わり step>   (頭の入力の並びは policy_server.py の x: 8-10 読み・23-25 最初の点・29 ZL-e・30 浮き・31,32 指幅・39 持ち)"""
import json, sys, glob, numpy as np
n, key, ep, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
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
        g = glob.glob(f"/root/sim/out/{n}_{k}_tj/*{r['task'][:60]}*_ep{r['ep']}.npz"); T = np.load(g[0])["traj"]
        print(n, r["task"][:50], "ep", ep, "done", r["done"], "step", r["steps"], "物", [round(v, 3) for v in (r.get("obj0") or [0, 0, 0])[:3]])
        for d in e:
            if d["t"] < a or d["t"] > b: continue
            p = T[min(d["t"] - 1, len(T) - 1), :3]; x = d["x"]
            print("   t%3d g%+.0f 手 %.3f %.3f %.3f | 読(絶対) %.3f %.3f %.3f | 初(絶対) %.3f %.3f %.3f | st %s | 浮 %+.2f 幅 %+.2f %+.2f 持 %d" % (
                d["t"], d["g"], p[0], p[1], p[2], p[0] + x[8], p[1] + x[9], p[2] + x[10], p[0] + x[23], p[1] + x[24], p[2] + x[25], " ".join("%+.2f" % v for v in x[3:8]), x[30], x[31], x[32], int(x[39])))

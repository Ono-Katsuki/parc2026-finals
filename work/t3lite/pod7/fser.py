"""指の幅の時系列(xlog の x[6] x[7] = 指 1・指 2 の関節、x[32] から w を戻す)と、持ち x[39]・浮き x[30]・指の指令 g・手の速さ。
usage: fser.py <名_条件> <課題名の一部> <ep> <始め> <終わり>"""
import json, sys, numpy as np
n, pat, ep, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
for k in (0, 1):
    R = json.load(open(f"/root/sim/out/{n}_{k}.json")); R = R if isinstance(R, list) else R.get("rows", R)
    eps, cur = [], None
    for l in open(f"/root/sim/out/{n}_{k}.xlog"):
        d = json.loads(l)
        if "reset" in d: cur = []; eps.append(cur)
        elif "x" in d and cur is not None: cur.append(d)
    eps = [e for e in eps if e]
    for r, e in zip(R, eps):
        if pat in r["task"] and r["ep"] == ep:
            print(n, r["task"][:60], "ep", ep, "done", r["done"], "step", r["steps"])
            pw = None
            for d in e:
                x = d["x"]; w = x[6]
                if a <= d["t"] <= b:
                    print("   t %3d g %+d 指1 %.5f 指2 %.5f  開き切りとの差 %+.2fmm  1 step の変化 %+.3fmm  r0 %+.3f %+.3f %+.3f  dz %+.2f 浮 %+.2f 開 %d 止 %d 持 %d" % (d["t"], int(d["g"] > 0) * 2 - 1, x[6], x[7], (w - .04) * 1000, 0 if pw is None else (w - pw) * 1000, x[8], x[9], x[10], x[34], x[30], x[37], x[38], x[39]))
                pw = w

#!/usr/bin/env python3
"""置き場の見当(手 + r1)の水平の誤差を、本当の置き場(rp の tgt0)と比べる(11/23・上げた回だけ)。
   出す数: 始め(t0)・運びの始め(物が 3cm 上がった step)・離す直前 の誤差[cm]と、done かどうか。tgt0 の無い回は数えない。
   usage: place_err.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; import os; _D = {}
def DEST(sk):
    if sk not in _D: f = P + f"dest_{sk}.json"; _D[sk] = json.load(open(f)) if os.path.exists(f) else {}
    return _D[sk]
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; rows = []; nt = 0
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur); R = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); R[(r["task"], r["ep"])] = r
    for j, E in zip(J, eps):
        r = R.get((j["task"], j["ep"]))
        if r is None: continue
        op = np.array(r["op"]); gw = np.array(r["gw"]); lift = op[:, 2] - op[0, 2]; up = np.where(lift > .03)[0]
        if len(up) == 0: continue
        tg0 = r.get("tgt0"); kind = "領域"
        if tg0 is None:   # 置き場が物(皿・椀など): dest_pos.py の書き出しから初期状態の位置を取る(done の幅は中心どうし 3cm)
            dp = DEST(sk).get(j["task"]); kind = "物"
            if dp is None or j["ep"] >= len(dp["pos"]) or dp["goal"][0][1] not in dp["pos"][j["ep"]]: nt += 1; continue
            tg0 = dp["pos"][j["ep"]][dp["goal"][0][1]]
        tg = np.array(tg0); rel = [t for t in range(up[0], len(gw)) if gw[t] > .03]; t1 = rel[0] if rel else len(gw) - 1
        f = lambda d: 100 * float(np.hypot(*((np.array(d["e"][:3]) + np.array(d["r1"][:3]))[:2] - tg[:2])))
        D = {d["t"]: d for d in E}; g = lambda t: f(D[min(D, key=lambda x: abs(x - t))])
        rows.append((sk, j["task"][:50], j["ep"], bool(j["done"]), g(E[0]["t"]), g(int(up[0])), g(t1 - 2), 100 * float(np.hypot(*(op[min(t1 + 5, len(op) - 1)][:2] - tg[:2]))), kind, 100 * float(np.hypot(*(op[-1][:2] - tg[:2])))))
A = np.array([r[4:8] for r in rows]); dn = np.array([r[3] for r in rows]); kd = np.array([r[8] for r in rows])
print(ver, "上げた回(置き場の座標あり)", len(rows), "本・done", int(dn.sum()), "| 座標なしで数えなかった", nt)
for nm, m in (("領域 done", dn & (kd == "領域")), ("領域 done でない", ~dn & (kd == "領域")), ("物 done", dn & (kd == "物")), ("物 done でない", ~dn & (kd == "物"))):
    if m.sum(): print(f"  {nm} {int(m.sum())} 本: 置き場の見当の誤差 中央[cm] 始め {np.median(A[m, 0]):.1f}・運びの始め {np.median(A[m, 1]):.1f}・離す直前 {np.median(A[m, 2]):.1f}(90% {np.percentile(A[m, 2], 90):.1f}・最大 {A[m, 2].max():.1f})| 離した直後の物 − 置き場 中央 {np.median(A[m, 3]):.1f}")
if V:
    for r in sorted([r for r in rows if r[8] == "物" or "-a" in sys.argv], key=lambda r: (r[0], r[1], r[2]))[:60]: print("  ", r[8], r[0], r[1], f"ep{r[2]}", "done" if r[3] else "----", f"見当の誤差 始め {r[4]:.1f} → 離す直前 {r[6]:.1f}cm | 物 − 置き場 離した直後 {r[7]:.1f}・終わり {r[9]:.1f}cm")

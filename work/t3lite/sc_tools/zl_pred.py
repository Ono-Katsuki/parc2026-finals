#!/usr/bin/env python3
"""着地の型(押しつけ / 空中で離す)を「掴んだ高さ ZL − 置き場の見当の高さ」で言い当てられるかを見る(11/23・sim は回さない)。
   規則(mini_dagger.Teacher を頭の入力の決めで動かす形): 持っている間は物の高さを ZL+3cm 以上に留める(mini4.py see / policy_server.py)。
   離す条件は 物の高さ ≤ 置き場 + 7.5cm なので、ZL − 置き場 > 4.5cm だと止まるまで離さない(= 押しつけ)はず。
   ZL = 掴む前(持っていない・指が開いている)の最後の step の e_z + r0z。置き場の高さ = 持っている間の e_z + r1z の中央。
   usage: zl_pred.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; rows = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    assert len(eps) == len(J), (sk, len(eps), len(J))
    R = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); R[(r["task"], r["ep"])] = r
    for j, E in zip(J, eps):
        r = R.get((j["task"], j["ep"]))
        if r is None or not r["done"]: continue
        gw = np.array(r["gw"]); z = np.array(r["op"])[:, 2]; lift = z - z[0]; up = np.where(lift > .03)[0]
        if len(up) == 0: continue
        rel = [t for t in range(up[0], len(gw)) if gw[t] > .03]; t1 = rel[0] if rel else len(gw) - 1; t0 = t1
        while t0 > up[0] and gw[t0 - 1] < gw[t0] - 1e-4: t0 -= 1
        drop = float(z[t0] - z[-1]); mode = "押しつけ" if drop < .005 else "空中"
        D = [d for d in E if d["t"] <= t0 + 1]   # dbg の t は 1 始まりのことがあるので 1 step の余裕
        pre = [d for d in D if not d["held"] and d["w"] > .03]; hd = [d for d in D if d["held"] and d["t"] >= up[0]]
        if not pre or not hd: continue
        zl = pre[-1]["e"][2] + pre[-1]["r0"][2]; tz = float(np.median([d["e"][2] + d["r1"][2] for d in hd]))
        rows.append((sk, j["task"], j["ep"], mode, zl - tz, drop, zl, tz, float(z[0]), float(z[-1])))
d = np.array([r[4] for r in rows]); m = np.array([r[3] == "押しつけ" for r in rows])
print(f"{ver}: done で上がった {len(rows)} 本 | 押しつけ {m.sum()} / 空中 {(~m).sum()}")
for th in (.03, .04, .045, .05, .06):
    p = d > th; print(f"  ZL − 置き場 > {th * 100:.1f}cm と読む: 押しつけを当てた {int((p & m).sum())}/{int(m.sum())}・空中を押しつけと読んだ {int((p & ~m).sum())}/{int((~m).sum())}")
print("  押しつけの ZL − 置き場[cm]:", np.round(np.sort(d[m]) * 100, 1).tolist()); print("  空中の   ZL − 置き場[cm]:", np.round(np.sort(d[~m]) * 100, 1).tolist())
if V:
    for r in sorted(rows, key=lambda r: -r[4]): print("  ", r[3], r[0], r[1][:56], f"ep{r[2]} ZL−置き場 {r[4] * 100:+5.1f}cm 落とし {r[5] * 100:4.1f}cm | ZL {r[6]:.3f} 置き場の見当 {r[7]:.3f} | 物の本当の高さ 始め {r[8]:.3f} 終わり {r[9]:.3f}")

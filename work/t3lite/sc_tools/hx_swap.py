#!/usr/bin/env python3
"""頭に聞く(11/23・sim もサーバも回さない。頭の MLP だけ cpu): 粘っている step(置き場の真上・離してよい高さ・指の出力は閉じ)の入力 x の一部を、
   同じ回の「離した step」(粘りのあとで指の出力が初めて開きになった step)の値に差し替えると、指の出力が開きに変わるか。入力の群ごとに数える。
   → その回で、最後に離す決め手になった入力はどれか。逆(離した step の入力の一部を、粘りの最初の step の値に戻すと閉じに戻るか)も出す。
   入力 x は探針 px(work/t3lite/px_patch.py)の記録から(組み直しではない)。
   usage: hx_swap.py <版(px)> <組_k …> [-v](-v: 粘りの最初と離した step の入力の値を群ごとに)"""
import sys, numpy as np, torch
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/work/t3lite/sc_tools"); import hx_lib as L
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; H, mu, sd, hd = L.head()
G = [("向き", [3, 4, 5]), ("指 2 本の位置", [6, 7]), ("物−手 水平", [8, 9, 14, 15, 20, 21]), ("物−手 高さ", [10, 16, 22]), ("置き場−手 水平", [11, 12, 17, 18]), ("置き場−手 高さ", [13, 19]),
     ("最初の見当−手 水平", [23, 24, 26, 27]), ("最初の見当−手 高さ", [25, 28]), ("ZL−手", [29]), ("浮き lf", [30]), ("指の幅", [31, 32]), ("指の速さ", [33]), ("上下の速さ", [34]), ("静止の旗", [38]),
     ("手の高さ全部", [13, 19, 25, 28, 29]), ("水平全部", [8, 9, 14, 15, 20, 21, 11, 12, 17, 18, 23, 24, 26, 27]), ("速さ全部", [33, 34, 38])]
def g(X):
    with torch.no_grad(): return H((torch.as_tensor(np.asarray(X, np.float32)) - mu) / sd)[:, 6].numpy()
tot = {k: 0 for k, _ in G}; tb = {k: 0 for k, _ in G}; ns = ne = 0
for sk in a[1:]:
    for j, E in L.eps(ver, sk):
        zg = None; up = False; st = []; rel = None
        for d in E:
            if not d["held"]: zg = None if d["w"] > .03 else zg; continue
            if zg is None: zg = d["e"][2]
            if d["e"][2] - zg > .03: up = True
            pb = d.get("pb")
            if not pb or "x" not in d: continue
            near = float(np.hypot(d["r0"][0] - d["r1"][0], d["r0"][1] - d["r1"][1])) < .04
            if up and near and pb["oz"] <= .075 and d["g"] > 0 and rel is None: st.append(d)
            elif st and rel is None and d["g"] < 0: rel = d
        if not st or rel is None: continue
        Xs = np.array([d["x"] for d in st], np.float32); xr = np.array(rel["x"], np.float32); chk = float(np.abs(g(Xs) - np.array([d["g"] for d in st])).max())
        fl = {}; bk = {}
        for k, ix in G:
            Y = Xs.copy(); Y[:, ix] = xr[ix]; fl[k] = int((g(Y) < 0).sum())
            y = xr.copy(); y[ix] = Xs[0][ix]; bk[k] = float(g(y[None])[0])
        ne += 1; ns += len(st)
        for k, _ in G: tot[k] += fl[k]; tb[k] += bk[k] > 0
        print(f"{sk} {str(j['task'])[:34]:34s} ep{j['ep']} {'done' if j['done'] else '----'}{'衝' if j['collided'] else '  '} {j['steps']:3d} | 粘り {len(st):2d} step(t={st[0]['t']}〜{st[-1]['t']})離し t={rel['t']} g {rel['g']:+.2f} 検算 {chk:.3f}")
        print("     差し替えで開きに変わる step: " + " ".join(f"{k} {fl[k]}" for k, _ in G if fl[k]))
        print("     戻すと閉じに戻る(離した step の g): " + " ".join(f"{k} {bk[k]:+.2f}" for k, _ in G if bk[k] > rel["g"] + .15))
        if V:
            x0 = Xs[0]
            for k, ix in G[:14]: print(f"       {k:12s} 粘りの最初 " + " ".join(f"{v:+.3f}" for v in x0[ix][:3]) + " → 離し " + " ".join(f"{v:+.3f}" for v in xr[ix][:3]))
print(f"合計: {ne} 本・粘り {ns} step | 開きに変わる step: " + " ".join(f"{k} {tot[k]}" for k, _ in G) + " | 戻すと閉じに戻る回: " + " ".join(f"{k} {tb[k]}" for k, _ in G if tb[k]))

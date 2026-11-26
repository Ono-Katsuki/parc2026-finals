"""★ 11/20 09:10 Jev 化 2: 生成の点と頭(層 14・18)の点の混ぜ方を、1 枚ごとの結果(jev8_rows_cf.json)から sim なしで比べる。
  きっかけ: 通しの最初の画で、置く点を生成と頭が外す本はあまり重ならない(c951 生成 6・層 14 の頭 7・両方 1)→ 良い方を選べれば大外しは減る。選び方を c7_ho で決めて e2_* で確かめる。
  usage: python jev8_mix.py work/t3lite/j8b/jev8_rows_cf.json"""
import json, sys, numpy as np
R = json.load(open(sys.argv[1])); DS = ["c7_ho", "gt_view_ho", "e2_c951", "e2_u951", "e2_ucl", "gt_u40"]
def load(d, kind):   # → 本当の点 Y・生成 G・頭 14 A・頭 18 B(各 [n,2])と確かさ
    a = {r["f"]: r for r in R["L14_" + d]}; b = {r["f"]: r for r in R["L18_" + d]}; o = []
    for f, r in a.items():
        g = r["gp"] if kind == "pick" else r["gt"]
        if g is None or (kind == "place" and r["y"][4] <= 0): continue
        y = r["y"][:2] if kind == "pick" else r["y"][2:4]; ja = r["jp"] if kind == "pick" else r["jt"]; jb = b[f]["jp"] if kind == "pick" else b[f]["jt"]
        o.append(y + g + ja[:2] + jb[:2] + [ja[2], jb[2], ja[3], jb[3]])
    o = np.array(o); return o[:, :2], o[:, 2:4], o[:, 4:6], o[:, 6:8], o[:, 8:]
e = lambda P, Y: np.hypot(*(P - Y).T); n8 = lambda P, Y: int((e(P, Y) > 8).sum()); dd = lambda P, Q: np.hypot(*(P - Q).T)
def rules(G, A, B, C, th):
    o = {"生成": G, "頭14": A, "頭18": B, "3 つの中央": np.median(np.stack([G, A, B]), 0), "生成と頭14 の平均": (G + A) / 2}
    ag = dd(A, B) < th["ag"]; far = (dd(G, A) > th["far"]) & (dd(G, B) > th["far"]); H = (A + B) / 2
    o["頭 2 つが揃い生成が離れたら頭"] = np.where((ag & far)[:, None], H, G)
    o["頭14 が確かなら頭14"] = np.where((C[:, 0] > th["c"])[:, None], A, G)
    o["頭 2 つが揃えば頭の平均"] = np.where(ag[:, None], H, G)
    return o
for kind in ("place", "pick"):
    Y, G, A, B, C = load("c7_ho", kind); best = None
    for ag in (3, 4, 6, 8):
        for far in (6, 8, 12, 16):
            for c in (.2, .3, .4, .5, .6):
                o = rules(G, A, B, C, dict(ag=ag, far=far, c=c)); k = (n8(o["頭 2 つが揃い生成が離れたら頭"], Y), n8(o["頭14 が確かなら頭14"], Y), n8(o["頭 2 つが揃えば頭の平均"], Y))
                if best is None: best = [(k[0], ag, far), (k[1], c), (k[2], ag)]
                if k[0] < best[0][0]: best[0] = (k[0], ag, far)
                if k[1] < best[1][0]: best[1] = (k[1], c)
                if k[2] < best[2][0]: best[2] = (k[2], ag)
    print(f"== {'置く' if kind == 'place' else '掴む'}(c7_ho で選んだ値: 揃い+離れ {best[0]}・確かさ {best[1]}・揃い {best[2]})")
    for d in DS:
        Y, G, A, B, C = load(d, kind); line = f"{d} n {len(Y)}: "
        o = rules(G, A, B, C, dict(ag=best[0][1], far=best[0][2], c=best[1][1])); o2 = rules(G, A, B, C, dict(ag=best[2][1], far=8, c=.5)); o["頭 2 つが揃えば頭の平均"] = o2["頭 2 つが揃えば頭の平均"]
        ora = np.minimum(np.minimum(e(G, Y), e(A, Y)), e(B, Y))
        print(line + " / ".join(f"{k} {n8(v, Y)}(中央 {np.median(e(v, Y)):.1f})" for k, v in o.items()) + f" / 一番良いのを選べたら {int((ora > 8).sum())}")

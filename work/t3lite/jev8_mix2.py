"""★ 11/20 09:30 「置くに効くなら別にも効くのでは」(ユーザー): 掴む点でも、外す本が重ならない読み手を足せば中央が効くかを sim なしで見る。
  読み手: 生成(ft23b)・頭 14・頭 18(jev8_rows_cf.json)+ 学習の違う Qwen の生成(qv_<レグ>.json: ft22v・ft23a・あれば ft23d)。
  usage: python jev8_mix2.py work/t3lite/j8b/jev8_rows_cf.json <qv の置き場> ft22v ft23a [...] [--ds c7_ho,gt_view_ho,gt_u40] [--qvpat qv_{}.json]"""
import json, re, sys, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("rows"); ap.add_argument("qvdir"); ap.add_argument("legs", nargs="*"); ap.add_argument("--ds", default="c7_ho,gt_view_ho,gt_u40"); ap.add_argument("--qvpat", default="qv_{}.json"); a = ap.parse_args()
R = json.load(open(a.rows))
def px(key, ans):
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans or ""); return None if not m else [float(m.group(2)) / 1000 * 128, 127 - float(m.group(1)) / 1000 * 128]
QV = {l: {(r["d"], r["f"]): r["ans"] for r in json.load(open(f"{a.qvdir}/{a.qvpat.format(l)}"))} for l in a.legs}
e = lambda P, Y: np.hypot(*(np.array(P) - np.array(Y)).T)
for kind, key in (("掴む", "pick"), ("置く", "place")):
    print("==", kind)
    for d in a.ds.split(","):
        A = {r["f"]: r for r in R["L14_" + d]}; B = {r["f"]: r for r in R["L18_" + d]}; rows = []
        for f, r in A.items():
            g = r["gp"] if key == "pick" else r["gt"]; y = r["y"][:2] if key == "pick" else r["y"][2:4]
            if g is None or (key == "place" and r["y"][4] <= 0): continue
            o = [px(key, QV[l].get((d, f))) for l in a.legs]
            if any(v is None for v in o): continue
            rows.append((y, g, (r["jp"] if key == "pick" else r["jt"])[:2], (B[f]["jp"] if key == "pick" else B[f]["jt"])[:2], o))
        Y = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); H1 = np.array([r[2] for r in rows]); H2 = np.array([r[3] for r in rows]); O = [np.array([r[4][i] for r in rows]) for i in range(len(a.legs))]
        n8 = lambda P: f"{int((e(P, Y) > 8).sum())}(25px 超 {int((e(P, Y) > 25).sum())}・中央 {np.median(e(P, Y)):.1f})"; med = lambda *Ps: np.median(np.stack(Ps), 0)
        s = f"{d} n {len(Y)}: 生成 {n8(G)} / " + " / ".join(f"{l} {n8(O[i])}" for i, l in enumerate(a.legs)) + f" / 生成+頭 2 つ {n8(med(G, H1, H2))}"
        if len(O) >= 2: s += f" / 生成 3 本({'+'.join(a.legs[:2])}){n8(med(G, O[0], O[1]))} / 生成 3 本+頭 2 つ {n8(med(G, H1, H2, O[0], O[1]))}"
        allm = np.minimum.reduce([e(G, Y), e(H1, Y), e(H2, Y)] + [e(o, Y) for o in O]); s += f" / どれか 1 つでも合う本を選べたら {int((allm > 8).sum())}"
        print(s)

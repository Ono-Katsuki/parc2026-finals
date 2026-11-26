import json, sys, numpy as np
T = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    E = []
    for l in open(f):
        r = json.loads(l)
        if "white mug" not in r["ins"]: continue
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    print(f.split("/")[-1])
    for k, e in enumerate(E[:10]):
        a = np.array(T[str(k)]["porcelain_mug_1_main"]); b = np.array(T[str(k)]["white_yellow_mug_1_main"])
        p1 = np.array(e[0]["prior"][:3]); d1 = p1 - a
        # 最初の掴み: 最初に held になった step の手先
        h = [r for r in e if r["nrq"] == 0 and r["held"]][:1]; g = (np.array(h[0]["e"]) - a) if h else None
        p2 = [r["prior"] for r in e if r["nrq"] == 1][:1]; d2 = (np.array(p2[0][:3]) - b) if p2 else None
        f2 = lambda d: "   なし   " if d is None else f"x {d[0]*100:+5.1f} y {d[1]*100:+5.1f}"
        print(f"  init {k} 1つ目の見当 {f2(d1)} | 掴んだ手先−物 {f2(g)} | 2つ目の見当 {f2(d2)}")

#!/usr/bin/env python3
"""★ 11/20 09:35 掴む点の大外し(8px 超)を分類する(ユーザーの指示)。sim なし。
   jev8_rows_cf.json の生成の点(gp)と本当の点(y)、画の npz の meta(置き場 tgt・手先 eef の画素・条件 cond・物の名前)を突き合わせる。
   分類: 画の外(本当の点が画面に無い)/ 置き場を指した / 手先を指した / 頭 2 つも同じ所を指す(= 別の何かを物と読んだ)/ ばらばら。条件(視点・見た目・ノイズ)別・物別の外し率も。
   usage: pick_miss.py <rows.json> <データ名 c7_ho> <npz の置き場> [並べた画の出力 png]"""
import sys, json, glob, os, re, collections, numpy as np
R = json.load(open(sys.argv[1])); D = sys.argv[2]; NP = sys.argv[3]; OUT = sys.argv[4] if len(sys.argv) > 4 else None
A = {r["f"]: r for r in R["L14_" + D]}; B = {r["f"]: r for r in R["L18_" + D]}; dist = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))
rows = []
for f, r in A.items():
    if r["gp"] is None: continue
    p = f if os.path.isabs(f) else os.path.join(NP, f)
    if not os.path.isfile(p): continue
    m = json.loads(str(np.load(p, allow_pickle=True)["meta"])); y = r["y"][:2]; g = r["gp"]; e = dist(g, y)
    pr = m.get("pix_rowcol", {}); tg = r["y"][2:4] if r["y"][4] > 0 else None; h1, h2 = r["jp"][:2], B[f]["jp"][:2]
    edge = min(y[0], y[1], 127 - y[0], 127 - y[1])
    c = "合う" if e <= 8 else "画の外・端 4px 以内" if (not r.get("tin", True) or edge < 4) else "置き場を指した" if tg and dist(g, tg) <= 8 else "頭 2 つも同じ所(別の物)" if dist(g, h1) <= 8 and dist(g, h2) <= 8 else "頭は合っている(生成だけ外す)" if dist(h1, y) <= 8 and dist(h2, y) <= 8 else "ばらばら"
    cond = m.get("cond", ""); v = m.get("view") or [0, 0, 100, 0, 0]
    rows.append(dict(f=f, p=p, e=e, c=c, y=y, g=g, h1=h1, h2=h2, tg=tg, obj=re.sub(r"_\d+$", "", m.get("obj_name", "?")), task=m.get("task", "?"), ins=m.get("instruction", ""), cond=cond, view=v, noise=bool(re.search(r"\|n\d", cond)), tex=cond.split("|")[0] if "|" in cond else "", edge=edge))
n = len(rows); bad = [r for r in rows if r["e"] > 8]; print(f"{D}: {n} 枚・掴む 8px 超 {len(bad)}(25px 超 {sum(r['e'] > 25 for r in rows)})")
print("  型:", dict(collections.Counter(r["c"] for r in bad).most_common()))
def tab(name, key, top=12):
    d = collections.defaultdict(lambda: [0, 0])
    for r in rows: k = key(r); d[k][0] += 1; d[k][1] += r["e"] > 8
    print(f"  {name}: " + " / ".join(f"{k} {b}/{a}" for k, (a, b) in sorted(d.items(), key=lambda kv: -kv[1][1] / max(kv[1][0], 1))[:top] if a >= 5))
tab("物", lambda r: r["obj"]); tab("部屋", lambda r: r["task"].split("_SCENE")[0][2:]); tab("ノイズ", lambda r: "あり" if r["noise"] else "なし")
tab("水平の視点", lambda r: "0" if abs(r["view"][0]) < 1 else "〜20°" if abs(r["view"][0]) <= 20 else "〜45°" if abs(r["view"][0]) <= 45 else "45° 超"); tab("垂直", lambda r: str(int(r["view"][1]))); tab("距離", lambda r: "近 <95" if r["view"][2] < 95 else "遠 >105" if r["view"][2] > 105 else "100 前後")
tab("本当の点の端からの距離", lambda r: "4px 未満" if r["edge"] < 4 else "4〜12px" if r["edge"] < 12 else "12px 以上"); tab("課題", lambda r: r["task"][2:60], 10)
if OUT:
    from PIL import Image, ImageDraw
    bad.sort(key=lambda r: (r["c"], -r["e"])); S = 3; W = 8; H = (len(bad) + W - 1) // W; im = Image.new("RGB", (W * 128 * S, H * (128 * S + 14)), "white"); dr = ImageDraw.Draw(im)
    for i, r in enumerate(bad):
        a = Image.fromarray(np.load(r["p"], allow_pickle=True)["image"]).resize((128 * S, 128 * S)); x0, y0 = (i % W) * 128 * S, (i // W) * (128 * S + 14); im.paste(a, (x0, y0 + 14))
        def mk(p, col, rad):
            if p is not None: dr.ellipse([x0 + p[1] * S - rad, y0 + 14 + p[0] * S - rad, x0 + p[1] * S + rad, y0 + 14 + p[0] * S + rad], outline=col, width=2)
        mk(r["y"], "lime", 7); mk(r["g"], "red", 7); mk(r["h1"], "yellow", 4); mk(r["h2"], "orange", 4); mk(r["tg"], "cyan", 4); dr.text((x0 + 2, y0 + 1), f"{i} {r['c'][:6]} {r['obj'][:22]} {r['e']:.0f}px", fill="black")
    im.save(OUT); print("  画:", OUT, "(緑 = 本当・赤 = 生成・黄/橙 = 頭 14/18・水色 = 置き場)")
    for i, r in enumerate(bad): print(f"   {i} [{r['c']}] {r['e']:.0f}px {r['obj']} | {r['ins'][:90]} | {r['cond'][:60]}")

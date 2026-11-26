#!/usr/bin/env python3
"""★ 11/21 点検専用: req_col.sh(PARC_T3_REQDUMP)が集めた「1 つ離した後」の画面の置き場を数え、正解の点を絵に重ねて見る。
   数: 課題ごと・種ごと・離してからの step ごと・正解にした組(0 = 1 つ目の組 / 1 = 2 つ目)・画面の外に出た点。
   絵: Qwen に渡す向き(生の画像を 180° 回す = vlm_ft5.py と同じ)に、掴む物 = 赤・置き先 = 緑・手先 = 青 の印。出力 <置き場>_chk.png(本ごとに 1 枚ずつ、最大 --n 枚)。
   usage: req_chk.py <置き場> [--n 24] [--seed 601]   印 REQCHK_DONE"""
import sys, json, glob, os, collections
import numpy as np
from PIL import Image, ImageDraw
d = sys.argv[1].rstrip("/"); N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 24; SD = sys.argv[sys.argv.index("--seed") + 1] if "--seed" in sys.argv else None
F = sorted(glob.glob(d + "/*.npz")); F = [f for f in F if SD is None or f"_s{SD}_" in f]
C = collections.Counter(); T = collections.defaultdict(lambda: [set(), 0, collections.Counter()]); out = 0; eps = {}
for f in F:
    z = np.load(f, allow_pickle=False); m = json.loads(str(z["meta"])); H, W = z["image"].shape[:2]
    k = [list(p) for p in m["pairs"]].index([m["obj_name"], m["region"]]); dd = m["t"] - m["rel"]
    C["種 %d" % m["seed"]] += 1; C["離して +%d" % dd] += 1; C["正解の組 %d" % k] += 1; C["満たした組の数 %d" % sum(m["sat"])] += 1
    t = T[m["task"]]; t[0].add((m["seed"], m["ep"])); t[1] += 1; t[2][k] += 1
    off = [kk for kk in ("obj", "tgt") if not (0 <= m["pix_rowcol"][kk][0] <= H - 1 and 0 <= m["pix_rowcol"][kk][1] <= W - 1)]
    out += bool(off); C["画面の外 " + "+".join(off)] += bool(off)
    eps.setdefault((m["task"], m["seed"], m["ep"], m["rel"]), []).append((dd, f))
print(f"{d}: 画面 {len(F)} 枚 / 本(離し) {len(eps)} / 課題 {len(T)}")
for k in sorted(C):
    if C[k]: print(f"  {k}: {C[k]}")
for t in sorted(T): print(f"  {t[:14]}…{t[-40:]}: 本 {len(T[t][0])} 画面 {T[t][1]} 正解の組 {dict(T[t][2])}")
ks = sorted(eps); pick = [ks[round(i * (len(ks) - 1) / max(1, min(N, len(ks)) - 1))] for i in range(min(N, len(ks)))] if ks else []
S = 3; tiles = []
for key in pick:
    dd, f = sorted(eps[key])[min(2, len(eps[key]) - 1)]; z = np.load(f, allow_pickle=False); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((W * S, H * S), Image.NEAREST); dr = ImageDraw.Draw(im)
    for kk, col in (("obj", (255, 0, 0)), ("tgt", (0, 255, 0)), ("eef", (0, 120, 255))):
        r, c = m["pix_rowcol"][kk]; x, y = (W - 1 - c) * S, r * S; dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
    dr.text((3, 2), f"{m['obj_name'][:16]} +{dd} s{m['seed']} e{m['ep']} sat{''.join(str(int(v)) for v in m['sat'])}", fill=(255, 255, 0)); tiles.append(im)
if tiles:
    cols = 6; rows = (len(tiles) + cols - 1) // cols; sh = Image.new("RGB", (cols * 128 * S, rows * 128 * S))
    for i, im in enumerate(tiles): sh.paste(im, ((i % cols) * 128 * S, (i // cols) * 128 * S))
    sh.save(d + "_chk.png"); print("絵", d + "_chk.png")
print("REQCHK_DONE")

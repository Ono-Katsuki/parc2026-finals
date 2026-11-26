#!/usr/bin/env python3
"""★ 11/21 データ作りの検査: fx_gen7.py(または gt_fx_v.py)の npz を、学習側 vlm_ft5.py と同じ式で答えにし、その答えを本当のカメラ行列 cm で戻して world の点と比べる(式の向きの取り違えを見る)。
   画も 1 枚にまとめて出す(モデルが見る向き = 180° 回し。赤 = 触れる点 A・青 = 向かう先 B)。 usage: fx_gen7_check.py <dir> [出力 png] [枚数=24]   印 FXGCHK_DONE"""
import glob, json, random, re, sys
import numpy as np
from PIL import Image, ImageDraw
d = sys.argv[1]; png = sys.argv[2] if len(sys.argv) > 2 else None; N = int(sys.argv[3]) if len(sys.argv) > 3 else 24
FS = sorted(glob.glob(d + "/*.npz")); random.Random(0).shuffle(FS); errA = []; errB = []; tiles = []; names = {}; noi = []; modes = {}
def back(c, r, z, CM, H, W):   # サーバの d3・fx_qeval.py の pt と同じ式
    u = W - 1 - c / 1000 * W; v = r / 1000 * H; z = z / 1000
    A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]); b = -np.array([(CM[0, 2] - u * CM[2, 2]) * z + CM[0, 3] - u * CM[2, 3], (CM[1, 2] - v * CM[2, 2]) * z + CM[1, 3] - v * CM[2, 3]])
    return np.r_[np.linalg.solve(A, b), z]
for f in FS:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]; CM = z["cm"]
    W_ = m["world"]; P_ = m["pix_rowcol"]; rc = lambda k: [round((W - 1 - P_[k][1]) / W * 1000), round(P_[k][0] / H * 1000), round(float(W_[k][2]) * 1000)]
    a, b = rc("obj"), rc("tgt"); errA.append(np.linalg.norm(back(*a, CM, H, W) - np.array(W_["obj"])) * 1000); errB.append(np.linalg.norm(back(*b, CM, H, W) - np.array(W_["tgt"])) * 1000)
    names[m["obj_name"]] = names.get(m["obj_name"], 0) + 1; noi.append(int(m.get("noise", 0) or 0)); modes[m["mode"]] = modes.get(m["mode"], 0) + 1
    if len(tiles) < N:
        im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((256, 256)); dr = ImageDraw.Draw(im)
        for (c, r, _), col in ((a, (255, 0, 0)), (b, (0, 80, 255))):
            x, y = c / 1000 * 256, r / 1000 * 256; dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
        dr.text((3, 3), re.sub(r"^F_|KITCHEN_", "", m["task"])[:34], fill=(255, 255, 0)); dr.text((3, 14), m["instruction"][:40], fill=(255, 255, 0)); tiles.append(im)
print(f"{d}: {len(FS)} 枚・答え → 本当のカメラで戻した点 と world の差: A 中央 {np.median(errA):.1f}mm 最大 {max(errA):.1f}・B 中央 {np.median(errB):.1f}mm 最大 {max(errB):.1f}(丸めの分だけのはず)")
print("  名前", names, "型", modes, f"ノイズあり {sum(n > 0 for n in noi)} / {len(noi)}")
if png and tiles:
    k = 6; sh = Image.new("RGB", (256 * k, 256 * ((len(tiles) + k - 1) // k)))
    for i, t in enumerate(tiles): sh.paste(t, (256 * (i % k), 256 * (i // k)))
    sh.save(png); print("  画", png)
print("FXGCHK_DONE")

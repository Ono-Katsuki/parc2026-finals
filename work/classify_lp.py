"""LIBERO-plus 公式データの摂動カテゴリを1フレームから推定する v1。

狙いは7分類ではなく **T1系(Background/Light)を高精度で検出して引き算する** こと。
出力: 各エピソードの特徴量と判定、カテゴリ別モンタージュ。
"""
import sys, glob, os
import numpy as np
import imageio.v3 as iio
from PIL import Image

def feats(fr):
    g = fr.mean(axis=2)
    hsv = np.asarray(Image.fromarray(fr).convert("HSV"), float)
    sat = hsv[..., 1]
    from scipy.ndimage import laplace, uniform_filter
    lap = laplace(g).var()
    h, w = g.shape
    border = np.ones_like(g, bool); border[h//4:3*h//4, w//4:3*w//4] = False
    hue = hsv[..., 0][border]
    sat_b = sat[border]
    hue_hist = np.histogram(hue[sat_b > 60], bins=18, range=(0, 255))[0]
    hue_div = (hue_hist > hue_hist.sum() * 0.02).sum() if hue_hist.sum() > 200 else 0
    # ★ 無彩色テクスチャ（大理石等）: 周縁の輝度の局所分散が高い
    lv = uniform_filter(g**2, 9) - uniform_filter(g, 9)**2
    tex_border = float(np.sqrt(np.clip(lv[border], 0, None)).mean())
    # ★ 霧: 低周波の雲状構造 = 強くぼかした画の分散が大きく彩度が無い
    low = uniform_filter(g, 31)
    cloud = float(low[border].std())
    return dict(bright=g.mean(), contrast=g.std(), sat_border=sat_b.mean(),
                lap=lap, hue_div=int(hue_div),
                sat_hi_frac=float((sat_b > 100).mean()),
                tex_border=tex_border, cloud=cloud)

def classify(f):
    if f["bright"] < 55: return "light_dark"
    if f["bright"] > 190: return "light_bright"
    # 霧: ①低コントラスト+低彩度 ②白飛び雲(明るい+彩度無し) ③雲状低周波構造
    # 霧は雲状で平滑（大理石・木目はテクスチャが強い）
    if f["contrast"] < 28 and f["sat_border"] < 40 and f["tex_border"] < 14: return "noise_fog"
    if f["bright"] > 120 and f["sat_border"] < 22 and f["tex_border"] < 12: return "noise_fog"
    if f["cloud"] > 32 and f["sat_border"] < 30 and f["tex_border"] < 14: return "noise_fog"
    if f["lap"] < 12: return "noise_blur"
    # 背景テクスチャ: 高彩度・色相多様・または無彩色でも局所テクスチャが強い(大理石)
    if f["sat_hi_frac"] > 0.30 or f["hue_div"] >= 6: return "background"
    if f["tex_border"] > 26: return "background"
    # 石・大理石: ほぼ無彩色なのに局所テクスチャが強い（木目は茶系で sat>20）
    if f["sat_border"] < 16 and f["tex_border"] > 13: return "background"
    return "other"

def main(src, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    PRI = ["light_dark", "light_bright", "noise_fog", "noise_blur", "background", "other"]
    for f in sorted(glob.glob(f"{src}/*.mp4")):
        cands = []
        fr0 = None
        for idx in (5, 30, 60):
            try:
                fr = iio.imread(f, index=idx)
            except Exception:
                continue
            ft = feats(fr); ft["cls"] = classify(ft); ft["_fr"] = fr
            cands.append(ft)
        if not cands: continue
        # 優先度順（摂動が1フレームでも出れば採用）。表示は発火フレーム
        best = min(cands, key=lambda c: PRI.index(c["cls"]))
        best["file"] = os.path.basename(f)
        rows.append(best)
    from collections import Counter
    print(Counter(r["cls"] for r in rows))
    # クラス別モンタージュ（最大24枚）
    for cls in sorted({r["cls"] for r in rows}):
        sel = [r for r in rows if r["cls"] == cls][:24]
        w, h = 128, 128
        cols = 6; rws = (len(sel) + cols - 1) // cols
        grid = Image.new("RGB", (cols * w, rws * h))
        for i, r in enumerate(sel):
            im = Image.fromarray(r["_fr"]).resize((w, h))
            grid.paste(im, ((i % cols) * w, (i // cols) * h))
        grid.save(f"{outdir}/montage_{cls}.png")
        print(f"{cls}: {len([r for r in rows if r['cls']==cls])}件 → montage_{cls}.png")
    import json
    json.dump([{k: v for k, v in r.items() if k != "_fr"} for r in rows],
              open(f"{outdir}/feats.json", "w"), indent=0, default=float)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

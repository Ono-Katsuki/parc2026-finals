"""基準照合版: 各エピソードを元タスクのクリーン基準フレームと比べて摂動を判定する。

領域別の色ヒストグラム距離で背景替え(大理石含む)を、構図相関でカメラを検出。
霧・ぼけ・明暗は画像単体の統計(v4)を併用。
"""
import sys, glob, os, json
import numpy as np
import imageio.v3 as iio
from PIL import Image
from scipy.ndimage import laplace, uniform_filter

def hs_hist(fr, mask):
    hsv = np.asarray(Image.fromarray(fr).convert("HSV"), float)
    h, s = hsv[..., 0][mask], hsv[..., 1][mask]
    H, _, _ = np.histogram2d(h, s, bins=(12, 6), range=((0, 255), (0, 255)))
    H = H.ravel(); return H / (H.sum() + 1e-9)

def chi2(a, b):
    return float(0.5 * ((a - b) ** 2 / (a + b + 1e-9)).sum())

def regions(shape):
    h, w = shape
    border = np.ones((h, w), bool); border[h//4:3*h//4, w//4:3*w//4] = False
    table = np.zeros((h, w), bool); table[int(h*0.62):, int(w*0.15):int(w*0.85)] = True
    return border, table

def solo_feats(fr):
    g = fr.mean(axis=2)
    hsv = np.asarray(Image.fromarray(fr).convert("HSV"), float)
    border, _ = regions(g.shape)
    sat_b = hsv[..., 1][border]
    low = uniform_filter(g, 31)
    return dict(bright=g.mean(), contrast=g.std(), lap=laplace(g).var(),
                sat_border=float(sat_b.mean()), cloud=float(low[border].std()))

def compare(fr, ref):
    h, w = fr.shape[:2]
    border, table = regions((h, w))
    d_border = chi2(hs_hist(fr, border), hs_hist(ref, border))
    d_table = chi2(hs_hist(fr, table), hs_hist(ref, table))
    allm = np.ones((h, w), bool)
    d_global = chi2(hs_hist(fr, allm), hs_hist(ref, allm))
    # ★ 物が滅多に映らない領域だけで背景を測る:
    #   四隅パッチ(床・壁)の中央値 + 最下段の帯(机の手前縁)
    cs = []
    ph, pw = int(h*0.22), int(w*0.22)
    for (ys, xs) in ((slice(0,ph),slice(0,pw)), (slice(0,ph),slice(w-pw,w)),
                     (slice(h-ph,h),slice(0,pw)), (slice(h-ph,h),slice(w-pw,w))):
        m = np.zeros((h, w), bool); m[ys, xs] = True
        cs.append(chi2(hs_hist(fr, m), hs_hist(ref, m)))
    d_corner = float(np.median(cs))
    strip = np.zeros((h, w), bool); strip[int(h*0.85):, int(w*0.1):int(w*0.9)] = True
    d_strip = chi2(hs_hist(fr, strip), hs_hist(ref, strip))
    a = np.asarray(Image.fromarray(fr).convert("L").resize((32, 32)), float)
    b = np.asarray(Image.fromarray(ref).convert("L").resize((32, 32)), float)
    a, b = a - a.mean(), b - b.mean()
    ncc = float((a * b).sum() / (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-9))
    # ★ 構造の相関: 背景替えは幾何を保存し、カメラは幾何を崩す。
    #   勾配強度を粗く均してから相関を取る(テクスチャの細かいエッジを潰す)
    def edgemap(im):
        g = np.asarray(Image.fromarray(im).convert("L").resize((64, 64)), float)
        gy, gx = np.gradient(g)
        e = np.sqrt(gx**2 + gy**2)
        e = uniform_filter(e, 5)
        return e - e.mean()
    ea, eb = edgemap(fr), edgemap(ref)
    encc = float((ea * eb).sum() / (np.sqrt((ea**2).sum() * (eb**2).sum()) + 1e-9))
    return d_border, d_table, d_global, d_corner, d_strip, ncc, encc

def classify(f, d_border, d_table, d_global, d_corner, d_strip, ncc, encc, rbright):
    if f["bright"] < 55: return "light_dark"
    if f["bright"] > 190 or (f["bright"] / max(rbright, 1e-9) > 1.9): return "light_bright"
    if f["bright"] / max(rbright, 1e-9) < 0.45: return "light_dark"
    if f["contrast"] < 28 and f["sat_border"] < 40: return "noise_fog"
    if f["cloud"] > 32 and f["sat_border"] < 30 and d_border > 0.25: return "noise_fog"
    if f["lap"] < 12: return "noise_blur"
    # 背景替え: 物の映らない四隅(床・壁) or 机の手前縁の色分布が変わる。
    #   物の配置替え(layout)は物体込みのヒストしか動かさないので誤検出しない
    # 運用点(v6): パレット(全体色分布)か机領域の距離。layout系の誤検出
    #   (~25-30%)はT2データの取りこぼしに留まり毒にならない。
    if d_global > 0.40 or d_table > 0.60: return "background"
    if ncc < 0.30: return "camera"
    return "other"

def main(src, outdir):
    os.makedirs(outdir, exist_ok=True)
    from huggingface_hub import hf_hub_download
    ep2task = {}
    epj = hf_hub_download("Sylvest/libero_plus_lerobot", "meta/episodes.jsonl", repo_type="dataset")
    for l in open(epj):
        r = json.loads(l); ep2task[r["episode_index"]] = r["tasks"][0]
    t2r = json.load(open("work/lp_probe/task2ref.json"))
    refs = {}
    rows = []
    PRI = ["light_dark", "light_bright", "noise_fog", "noise_blur", "background", "camera", "other"]
    for f in sorted(glob.glob(f"{src}/*.mp4")):
        ep = int(os.path.basename(f)[2:8])
        task = ep2task.get(ep)
        rid = t2r.get(task)
        if rid is None: continue
        if rid not in refs:
            refs[rid] = iio.imread(f"work/lp_probe/refs/{rid}.png")
        ref = refs[rid]
        rbright = ref.mean()
        cands = []
        for idx in (5, 30, 60):
            try: fr = iio.imread(f, index=idx)
            except Exception: continue
            if fr.shape != ref.shape:
                fr = np.asarray(Image.fromarray(fr).resize((ref.shape[1], ref.shape[0])))
            ft = solo_feats(fr)
            db, dt, dg, dc, ds2, ncc, encc = compare(fr, ref)
            ft.update(d_border=db, d_table=dt, d_global=dg, d_corner=dc,
                      d_strip=ds2, ncc=ncc, encc=encc)
            ft["cls"] = classify(ft, db, dt, dg, dc, ds2, ncc, encc, rbright)
            ft["_fr"] = fr
            cands.append(ft)
        if not cands: continue
        best = min(cands, key=lambda c: PRI.index(c["cls"]))
        best["file"] = os.path.basename(f); best["ep"] = ep
        rows.append(best)
    from collections import Counter
    print(Counter(r["cls"] for r in rows))
    for cls in sorted({r["cls"] for r in rows}):
        sel = [r for r in rows if r["cls"] == cls][:24]
        w = h = 128; cols = 6; rws = (len(sel) + cols - 1) // cols
        grid = Image.new("RGB", (cols * w, max(rws, 1) * h))
        for i, r in enumerate(sel):
            grid.paste(Image.fromarray(r["_fr"]).resize((w, h)), ((i % cols) * w, (i // cols) * h))
        grid.save(f"{outdir}/montage_{cls}.png")
        print(f"{cls}: {sum(1 for r in rows if r['cls']==cls)}件")
    json.dump([{k: v for k, v in r.items() if k != "_fr"} for r in rows],
              open(f"{outdir}/feats.json", "w"), indent=0, default=float)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

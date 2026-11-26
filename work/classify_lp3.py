#!/usr/bin/env python3
"""LIBERO-plus 学習データ(Sylvest/libero_plus_lerobot)の各エピソードに摂動カテゴリを付ける v3。

    ./venv/bin/python work/classify_lp3.py --cache <dir> --workers 2 --out work/lp_episode_labels.csv

## 前提(論文 arXiv:2510.13626 §データ生成 + 実データで確認)
- 学習データに含まれる変種は 6 つ: objects layout(2,400) / background / light / camera / language / noise(各 4,000)。
  **Robot Initial States は含まれない**(「姿勢変更の変種は自動生成軌跡の信頼性が低く追加しなかった」)。
  実測でも初期 EE 位置の逸脱は全タスクで p90 ≈ 2cm、>3cm は 35/14,347 本(通常の初期ノイズ)で、RIS の塊は無い。
- tasks.jsonl は 40 件 = 元タスク文のみ。Language Instructions の言い換え文は lerobot 変換で失われている。
  したがって**視覚的に clean なエピソードが language 変種**である可能性が高いが、区別は不可能なので "clean" と付ける。
- 手首カメラは正面カメラの摂動(camera/noise)を受けない。

## 判定(優先順位つき規則。基準は**タスク内の medoid フレーム**(データ自身から選ぶ; 外部の参照画像は使わない))
1. noise     : 正面の鮮鋭度が基準比 <0.35(ぼけ) / 高周波が基準比 >1.35(画素ノイズ) / 低コントラスト+雲状構造(霧)
2. camera    : エッジ画像の位相相関で ≥2px のずれ(96px 換算) or 位置合わせ後もエッジ相関 <0.4
3. background: 四隅・机領域の**構造**(正規化濃淡)の差分率(柄替え)
4. light     : ロボット胴体(灰色, 基準で切り出したマスク)の明るさ比 <0.85 / >1.2 or 色かぶり >1.06
5. background: 色分布(HS ヒストグラム χ²)だけの変化 / 全体相関の低下
6. layout    : 机領域にまとまった差分塊(物体の増減)
7. clean
複合(暗い+柄替え 等)が多いので、独立に立った手がかりを flags 列に全部残す(dim/tint/texture/hist/...)。

## 出力列
episode_index, task, stem(bddl), suite, category(公式名), cls(短縮), flags, length, medoid_ep, 特徴量
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
ROOT = R / "work/libero_plus_lerobot"
OFFICIAL = {"camera": "Camera Viewpoints", "light": "Light Conditions", "background": "Background Textures",
            "noise": "Sensor Noise", "layout": "Objects Layout", "clean": "clean"}
S = 96  # 特徴量計算の解像度


# ---------------------------------------------------------------- pass1: フレーム抽出
def _grab(ep: int, cam: str, want: set) -> dict:
    import av
    c = av.open(str(ROOT / f"videos/chunk-{ep // 1000:03d}/observation.images.{cam}/episode_{ep:06d}.mp4"))
    out = {}
    for i, f in enumerate(c.decode(c.streams.video[0])):
        if i in want:
            out[i] = f.to_ndarray(format="rgb24")
            if len(out) == len(want):
                break
    c.close()
    return out


def _work(args):
    from PIL import Image
    ep, L = args
    f0 = _grab(ep, "front", {0})[0]; w0 = _grab(ep, "wrist", {0})[0]
    small = lambda a: np.asarray(Image.fromarray(a).resize((S, S), Image.BILINEAR))
    return ep, small(f0), small(w0), f0[::4, ::4].copy()   # RAW: 画素ノイズ推定用(近傍を潰さない間引き)


def extract_frames(cache: Path, workers: int) -> dict:
    f = cache / "lp_frames.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in ("F0", "W0", "RAW")}
    from multiprocessing import Pool
    eps = [json.loads(l) for l in open(ROOT / "meta/episodes.jsonl")]
    jobs = [(e["episode_index"], e["length"]) for e in eps]; N = len(jobs)
    F0 = np.zeros((N, S, S, 3), np.uint8); W0 = np.zeros_like(F0); RAW = np.zeros((N, 64, 64, 3), np.uint8)
    t = time.time()
    with Pool(workers) as p:
        for k, (ep, a, c, d) in enumerate(p.imap(_work, jobs, chunksize=16)):
            F0[ep] = a; W0[ep] = c; RAW[ep] = d
            if k % 2000 == 0:
                print(f"  frames {k}/{N} {time.time()-t:.0f}s", flush=True)
    np.savez(f, F0=F0, W0=W0, RAW=RAW)
    return {"F0": F0, "W0": W0, "RAW": RAW}


# ---------------------------------------------------------------- 基本演算
def gray(a):
    return a.astype(np.float32).mean(-1)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def hs_hist(a, m):
    from PIL import Image
    hsv = np.asarray(Image.fromarray(a).convert("HSV"), np.float32)
    H, _, _ = np.histogram2d(hsv[..., 0][m], hsv[..., 1][m], bins=(12, 6), range=((0, 255), (0, 255)))
    H = H.ravel(); return H / (H.sum() + 1e-9)


def chi2(a, b):
    return float(0.5 * ((a - b) ** 2 / (a + b + 1e-9)).sum())


def edges(a):
    from scipy.ndimage import gaussian_filter, sobel
    g = gaussian_filter(gray(a), 1.0); e = np.log1p(np.hypot(sobel(g, 0), sobel(g, 1)))
    e = e - e.mean(); return e / (e.std() + 1e-9)


_WIN = np.outer(np.hanning(S), np.hanning(S)).astype(np.float32)


def phase_shift(e, ref_e):
    from scipy.ndimage import gaussian_filter
    A = np.fft.fft2(e * _WIN); B = np.fft.fft2(ref_e * _WIN)
    Rr = A * np.conj(B); Rr /= np.abs(Rr) + 1e-9
    r = gaussian_filter(np.real(np.fft.ifft2(Rr)), 1.0)
    k = np.unravel_index(np.argmax(r), r.shape)
    dy = k[0] if k[0] < S // 2 else k[0] - S; dx = k[1] if k[1] < S // 2 else k[1] - S
    es = np.roll(np.roll(e, -dy, 0), -dx, 1)
    return dx, dy, ncc(es[16:80, 16:80], ref_e[16:80, 16:80])


# ---------------------------------------------------------------- medoid(タスク内の基準フレーム)
def pick_medoids(F0, RAW, task, cache: Path) -> dict:
    """鮮鋭で、他のフレームと「ずれ 0」かつ「色分布が近い」ものが最多になるフレームを基準にする。"""
    from scipy.ndimage import gaussian_filter, laplace, median_filter
    f = cache / "medoid.json"
    if f.exists():
        return {k: int(v) for k, v in json.load(open(f)).items()}
    med = {}
    for ti, t in enumerate(sorted(set(task))):
        m = np.where(task == t)[0]; n = len(m)
        G0 = gray(F0[m])
        lap = np.array([laplace(gaussian_filter(g, 0.5)).var() for g in G0])
        raw = gray(RAW[m]); hf = np.array([np.std(r - median_filter(r, 3)) for r in raw])
        con = G0.reshape(n, -1).std(1)
        ok = ((lap >= np.percentile(lap, 40)) & (lap <= np.percentile(lap, 90))
              & (hf <= np.percentile(hf, 70)) & (con >= np.percentile(con, 30)))
        E = np.stack([edges(F0[i]) for i in m]); FE = np.fft.fft2(E * _WIN)
        allm = np.ones((S, S), bool); H = np.stack([hs_hist(F0[i], allm) for i in m])
        Gs = gaussian_filter(G0, (0, 1.5, 1.5)).reshape(n, -1); Gs = Gs - Gs.mean(1, keepdims=True)
        Gs /= np.linalg.norm(Gs, axis=1, keepdims=True) + 1e-9
        score = np.median(Gs @ Gs.T, 1); score[~ok] = -9
        rng = np.random.default_rng(ti); pool = np.where(ok)[0]
        cands = np.unique(np.concatenate([np.argsort(-score)[:12], rng.choice(pool, min(60, len(pool)), replace=False)]))
        best, bestv = None, -1.0
        for k in cands:
            Rr = FE * np.conj(FE[k]); Rr /= np.abs(Rr) + 1e-9
            r = np.real(np.fft.ifft2(Rr, axes=(1, 2))); pk = r.reshape(n, -1).argmax(1); dy = pk // S; dx = pk % S
            zero = (np.minimum(dy, S - dy) <= 1) & (np.minimum(dx, S - dx) <= 1)
            dh = 0.5 * ((H - H[k]) ** 2 / (H + H[k] + 1e-9)).sum(1)
            v = zero.mean() * (dh < 0.15).mean()
            if v > bestv:
                best, bestv = k, v
        med[t] = int(m[best])
        print(f"  medoid {t[:50]:50s} ep{m[best]} score {bestv:.2f}", flush=True)
    json.dump(med, open(f, "w"), indent=1)
    return med


# ---------------------------------------------------------------- 特徴量
NAMES = ["rncc", "ncc_s", "rbright_r", "rcast", "bright_r", "contrast", "contrast_r", "lap_r", "hf", "hf_r", "fog",
         "d_corner", "d_table", "d_all", "diff_table", "diff_corner", "diff_robot", "diff_big", "shift", "encc_al"]


def features(F0, RAW, task, med, cache: Path) -> np.ndarray:
    from PIL import Image
    from scipy.ndimage import gaussian_filter, laplace, median_filter, uniform_filter
    f = cache / "lp_feats_v3.npz"
    if f.exists():
        return np.load(f)["X"]
    N = len(task); X = np.zeros((N, len(NAMES)), np.float32)
    rbox = np.zeros((S, S), bool); rbox[:int(S * 0.40), int(S * 0.34):int(S * 0.70)] = True
    corner = np.zeros((S, S), bool); c = 20
    corner[:c, :c] = corner[:c, -c:] = corner[-c:, :c] = corner[-c:, -c:] = True
    table = np.zeros((S, S), bool); table[int(S * 0.42):, :] = True
    allm = np.ones((S, S), bool)
    rc = {}
    for i in range(N):
        t = task[i]
        if t not in rc:
            ref = F0[med[t]]; g = gray(ref); gs = gaussian_filter(g, 1.5)
            hsv = np.asarray(Image.fromarray(ref).convert("HSV"), np.float32)
            body = rbox & (hsv[..., 1] < 60) & (g > 90) & (g < 235)
            if body.sum() < 80:
                body = rbox
            rr = gray(RAW[med[t]])
            rc[t] = dict(gs=gs, rn=(gs - gs.mean()) / (gs.std() + 1e-9), body=body, rgb=ref[body].mean(0), br=g[body].mean(),
                         b=g.mean(), con=g.std(), lap=laplace(gaussian_filter(g, 0.5)).var(),
                         hf=float(np.std(rr - median_filter(rr, 3))), hc=hs_hist(ref, corner), ht=hs_hist(ref, table),
                         ha=hs_hist(ref, allm), e=edges(ref))
        r = rc[t]; body = r["body"]; a = F0[i]; g = gray(a); gs = gaussian_filter(g, 1.5)
        rgb = a[body].mean(0); ratio = (rgb + 1) / (r["rgb"] + 1)
        raw = gray(RAW[i]); hf = float(np.std(raw - median_filter(raw, 3)))
        gn = (gs - gs.mean()) / (gs.std() + 1e-9); d = np.abs(gn - r["rn"])
        big = uniform_filter((d > 1.0).astype(np.float32), 9) > 0.6
        dx, dy, encc_al = phase_shift(edges(a), r["e"])
        X[i] = [ncc(gs[rbox], r["gs"][rbox]), ncc(gs, r["gs"]), g[body].mean() / (r["br"] + 1e-9), float(ratio.max() / ratio.min()),
                g.mean() / (r["b"] + 1e-9), g.std(), g.std() / (r["con"] + 1e-9),
                laplace(gaussian_filter(g, 0.5)).var() / (r["lap"] + 1e-9), hf, hf / (r["hf"] + 1e-9),
                float(np.std(uniform_filter(g, 25)[corner])),
                chi2(hs_hist(a, corner), r["hc"]), chi2(hs_hist(a, table), r["ht"]), chi2(hs_hist(a, allm), r["ha"]),
                float((d[table] > 1.0).mean()), float((d[corner] > 1.0).mean()), float((d[rbox] > 1.0).mean()),
                float(big[table].mean()), float(np.hypot(dx, dy)), encc_al]
        if i % 3000 == 0:
            print(f"  feats {i}/{N}", flush=True)
    np.savez(f, X=X, names=np.array(NAMES))
    return X


def flags(x: dict) -> list[str]:
    """独立に立つ手がかり。複合摂動(暗い+床替え等)が多いので、主ラベルとは別に全部残す。"""
    f = []
    if x["lap_r"] < 0.35:
        f.append("blur")
    if x["hf_r"] > 1.35:
        f.append("pixnoise")
    if x["contrast_r"] < 0.7 and x["fog"] > 20:
        f.append("fog")
    if x["shift"] >= 2 or x["encc_al"] < 0.4:
        f.append("camshift")
    if x["diff_corner"] > 0.5 or x["diff_table"] > 0.35:
        f.append("texture")          # 構造(正規化した濃淡)が変わる = 床・机の柄替え
    if x["d_corner"] > 0.4 or x["d_table"] > 0.5 or x["ncc_s"] < 0.6:
        f.append("hist")             # 色分布だけ変わる(色かぶり照明でも立つ)
    if x["rbright_r"] < 0.85:
        f.append("dim")
    if x["rbright_r"] > 1.2:
        f.append("bright")
    if x["rcast"] > 1.06:
        f.append("tint")
    if x["diff_big"] > 0.03:
        f.append("blob")
    return f


def classify(x: dict) -> tuple[str, list[str]]:
    """主ラベル(優先順位): noise > camera > background(柄替え) > light > background(色分布) > layout > clean。
    ★ 「暗い+床の柄替え」は 1,498 本あり、light と background のどちらにも読める。柄替えは幾何を保ち
    色分布と構造の両方を変えるが、照明は構造を変えないので、構造の変化を background の根拠に採る(推測含む)。"""
    f = flags(x); s = set(f)
    if s & {"blur", "pixnoise", "fog"}:
        return "noise", f
    if "camshift" in s:
        return "camera", f
    if "texture" in s:
        return "background", f
    if s & {"dim", "bright", "tint"}:
        return "light", f
    if "hist" in s:
        return "background", f
    if "blob" in s:
        return "layout", f
    return "clean", f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="中間配列(フレーム/medoid/特徴量)の置き場")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(R / "work/lp_episode_labels.csv"))
    a = ap.parse_args()
    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    eps = [json.loads(l) for l in open(ROOT / "meta/episodes.jsonl")]
    task = np.array([e["tasks"][0] for e in eps]); length = np.array([e["length"] for e in eps])
    t2b = json.load(open(R / "work/lp_probe/task2bddl.json"))
    bddl = os.path.expanduser("~/dev/LIBERO-plus/libero/libero/bddl_files")
    t2stem, t2suite = {}, {}
    for t, p in t2b.items():
        stem = os.path.basename(p)[:-5]; t2stem[t] = stem
        suites = [s for s in ("libero_10", "libero_spatial", "libero_object", "libero_goal") if os.path.exists(f"{bddl}/{s}/{stem}.bddl")]
        assert len(suites) == 1, (t, suites)
        t2suite[t] = suites[0]
    fr = extract_frames(cache, a.workers)
    med = pick_medoids(fr["F0"], fr["RAW"], task, cache)
    X = features(fr["F0"], fr["RAW"], task, med, cache)
    res = [classify(dict(zip(NAMES, X[i]))) for i in range(len(task))]
    labs = [r[0] for r in res]
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode_index", "task", "stem", "suite", "category", "cls", "flags", "length", "medoid_ep"] + NAMES)
        for i, e in enumerate(eps):
            w.writerow([e["episode_index"], task[i], t2stem[task[i]], t2suite[task[i]], OFFICIAL[labs[i]], labs[i],
                        "+".join(res[i][1]), int(length[i]), med[task[i]]] + [f"{v:.4f}" for v in X[i]])
    labs = np.array(labs)
    print(collections.Counter(labs))
    cats = ["camera", "light", "background", "noise", "layout", "clean"]
    print(f"{'task':42s}", *[f"{c:>6s}" for c in cats], "    n")
    for t in sorted(set(task)):
        m = task == t; c = collections.Counter(labs[m])
        print(f"{t[:42]:42s}", *[f"{c[k]:6d}" for k in cats], f"{m.sum():5d}")
    fl = collections.Counter(f for r in res for f in r[1]); print("flags:", dict(fl))
    print(f"→ {a.out}")


if __name__ == "__main__":
    sys.exit(main())

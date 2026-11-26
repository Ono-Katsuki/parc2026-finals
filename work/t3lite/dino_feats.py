#!/usr/bin/env python3
"""★ 11/06 補正器のデータを固定の DINOv2-small のパッチ特徴(252px → 18×18)に直して保存(PCA 32 次元、float16)。物の見た目の暗記を防ぐ試し(SpawnNet の結論に沿う)。
   usage: dino_feats.py --data D1,D2 --out F.npz --frames 60000"""
import argparse, glob, io, re, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModel
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--frames", type=int, default=60000); ap.add_argument("--size", type=int, default=252); ap.add_argument("--pca", type=int, default=32); ap.add_argument("--pca-from", default=""); a = ap.parse_args()   # ★ 11/12 --pca-from: 既存の特徴ファイルの射影(P・mu)を使う = 追加分だけ抽出して学習側で連結できる
dev = "mps"; m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval(); MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]; G = a.size // 14
def enc(x):
    x = torch.as_tensor(x, device=dev).permute(0, 3, 1, 2).float() / 255; x = torch.nn.functional.interpolate(x, size=(a.size, a.size), mode="bilinear", align_corners=False); x = (x - MEAN) / STD
    with torch.no_grad(): return m(pixel_values=x).last_hidden_state[:, 1:]
fs = [f for d in a.data.split(",") for f in sorted(glob.glob(d + "/*.npz"))]; names = sorted({re.sub(r"_\d+\.npz$", "", f.split("/")[-1]) for f in fs}); rng = np.random.default_rng(0); dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"), np.uint8)
idx = []; st = {}
for i, f in enumerate(fs):
    z = np.load(f, allow_pickle=True); near = (np.linalg.norm(z["y"][:, :3], axis=1) < .3) | (z["l"] > .5); st[i] = (z["s"], z["p"], z["y"], z["l"])
    idx += [(i, j) for j in range(len(near)) if near[j] or rng.random() < .15]
print("候補", len(idx), flush=True); rng.shuffle(idx); idx = sorted(map(tuple, idx[:a.frames])); print("使う", len(idx), flush=True)
# PCA は最初の 3000 枚で
sam = [] if a.pca_from else [idx[i] for i in rng.choice(len(idx), 3000, replace=False)]; X = []
for k in range(0, len(sam), 64):
    ims = []
    for i, j in sam[k:k + 64]:
        z = np.load(fs[i], allow_pickle=True); ims += [dec(z["f"][j]), dec(z["w"][j])]
    X.append(enc(np.stack(ims)).cpu().numpy().reshape(-1, 384)[::7])
if a.pca_from: Z0 = np.load(a.pca_from); P = Z0["P"]; mu = Z0["mu"]; del Z0; print("射影を借りる", a.pca_from, P.shape, flush=True)
else: X = np.concatenate(X); mu = X.mean(0); U, S, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), 60000, replace=False)] - mu, full_matrices=False); P = Vt[:a.pca].astype(np.float32); print("PCA 分散", float((S[:a.pca] ** 2).sum() / (S ** 2).sum()), flush=True)
Pt = torch.as_tensor(P, device=dev); mut = torch.as_tensor(mu, device=dev); N = len(idx); F = np.zeros((N, G, G, a.pca), np.float16); W = F.copy(); C = np.zeros((N, 14), np.float32); Y = np.zeros((N, 6), np.float32); L = np.zeros(N, np.float32); T = np.zeros(N, np.int32); E = np.zeros(N, bool); cur = None; t0 = time.time(); buf = []
def flush():
    if not buf: return
    n0 = [b[0] for b in buf]; f = (enc(np.stack([b[1] for b in buf])) - mut) @ Pt.T; w = (enc(np.stack([b[2] for b in buf])) - mut) @ Pt.T
    F[n0] = f.reshape(len(buf), G, G, -1).cpu().numpy().astype(np.float16); W[n0] = w.reshape(len(buf), G, G, -1).cpu().numpy().astype(np.float16); buf.clear()
import refine_train as RT
for n, (i, j) in enumerate(idx):
    if cur != i: z = np.load(fs[i], allow_pickle=True); zf = z["f"]; zw = z["w"]; cur = i
    s, p, y, l = st[i]; buf.append((n, dec(zf[j]), dec(zw[j]))); C[n] = RT.cond(s[j:j + 1], p[j:j + 1])[0]; Y[n] = y[j]; L[n] = l[j]; nm = fs[i].split("/")[-1]; T[n] = names.index(re.sub(r"_\d+\.npz$", "", nm)); E[n] = int(nm.split("_")[-1][:-4]) % 1000 == 5
    if len(buf) == 64: flush()
    if n % 6400 == 0: print(n, f"{n/(time.time()-t0+1e-3):.0f} コマ/秒", flush=True)
flush(); np.savez(a.out, F=F, W=W, C=C, Y=Y, L=L, T=T, E=E, P=P, mu=mu); print("DINO_FEATS_DONE", flush=True)

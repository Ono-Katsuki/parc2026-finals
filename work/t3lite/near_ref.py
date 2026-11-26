#!/usr/bin/env python3
"""★ 11/08 近距離専用の補正器(縁つまみに要る mm を狙う)。dref4 は近・未把持で水平中央 1.04cm・2cm 内 66%。
   手首だけを 448px(32×32 パッチ)で DINOv2-small に通し、物 − 手先の相対位置を残差で詰める。
   見当は「正解 + dref4 並みの誤差(水平 σ1cm・高さ σ0.5cm)」で作る → 本番は dref4 の出力を見当として段重ね(切り替えなし・常に通す)。
   usage: near_ref.py feats --data D1,D2 --out N.npz --frames 30000 ; near_ref.py train --feats N.npz --out N.pt"""
import argparse, glob, io, re, sys, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
sys.path.insert(0, "work/t3lite")
from refine_dino import Stream
dev = "mps"
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--data"); ap.add_argument("--feats"); ap.add_argument("--out"); ap.add_argument("--frames", type=int, default=30000)
ap.add_argument("--size", type=int, default=448); ap.add_argument("--pca", type=int, default=32); ap.add_argument("--near", type=float, default=.12)
ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--nh", type=float, default=.01); ap.add_argument("--nz", type=float, default=.005); ap.add_argument("--mode", default="pick"); ap.add_argument("--pca-from", default=""); ap.add_argument("--noabs", action="store_true")   # ★ 11/12 手先の絶対位置を条件から外す[結果: near7 は公式スープで near6 と同じずれ・0/10 = 絶対位置の暗記ではなかった。原因は公式の缶が横倒しで学習に無い姿勢](公式のスープ缶で、学習した場面の物の置き場所へ 3 割引かれて y が 0.8〜1.1cm ずれ、指が缶の上に乗った)
a = ap.parse_args()

def unrot(s, y):   # ★ 11/12 手首を回した手本(refine_collect の YAWC): 推論側の NROT(mini3.Sense)と同じ包み = 物・置き場所への差を手先の座標へ回し(−θ)、状態の向きは開始時のものにする
    from scipy.spatial.transform import Rotation as Rt
    th = (Rt.from_rotvec(s[:, 3:6]) * Rt.from_rotvec(s[0, 3:6]).inv()).as_euler("xyz")[:, 2]; c, sn = np.cos(th), np.sin(th); s = s.copy(); y = y.copy(); s[:, 3:6] = s[0, 3:6]
    for k in (0, 3): y[:, k], y[:, k + 1] = c * y[:, k] + sn * y[:, k + 1], -sn * y[:, k] + c * y[:, k + 1]
    return s, y
def feats():
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval(); MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]; G = a.size // 14
    def enc(x):
        x = torch.as_tensor(x, device=dev).permute(0, 3, 1, 2).float() / 255; x = torch.nn.functional.interpolate(x, size=(a.size, a.size), mode="bilinear", align_corners=False); x = (x - MEAN) / STD
        with torch.no_grad(): return m(pixel_values=x).last_hidden_state[:, 1:]
    dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"), np.uint8)
    fs = [f for d in a.data.split(",") for f in sorted(glob.glob(d + "/*.npz"))]; names = sorted({re.sub(r"_\d+\.npz$", "", f.split("/")[-1]) for f in fs}); rng = np.random.default_rng(0); idx = []; st = {}
    for i, f in enumerate(fs):
        z = np.load(f, allow_pickle=True); ok = (np.linalg.norm(z["y"][:, :3], axis=1) < a.near) & (z["l"] < .5) if a.mode == "pick" else (np.linalg.norm(z["y"][:, 3:6], axis=1) < a.near) & (z["l"] > .5); st[i] = unrot(z["s"], z["y"]) if ("th" in z.files and abs(float(z["th"])) > 1) else (z["s"], z["y"]); idx += [(i, j) for j in np.where(ok)[0]]   # ★ place: 持っている間・置き場所の近く
    print("候補", len(idx), "ファイル", len(fs), flush=True); rng.shuffle(idx); idx = sorted(map(tuple, idx[:a.frames])); N = len(idx); print("使う", N, flush=True)
    sam = [] if a.pca_from else [idx[i] for i in rng.choice(N, 2000, replace=False)]; X = []
    for k in range(0, len(sam), 32):
        X.append(enc(np.stack([dec(np.load(fs[i], allow_pickle=True)["w"][j]) for i, j in sam[k:k + 32]])).cpu().numpy().reshape(-1, 384)[::9])
    if a.pca_from: Z0 = np.load(a.pca_from); P = Z0["P"]; mu = Z0["mu"]; del Z0; print("射影を借りる", a.pca_from, flush=True)   # ★ 11/12 追加分だけ抽出して学習側で連結する
    else: X = np.concatenate(X); mu = X.mean(0); U, S, Vt = np.linalg.svd(X[rng.choice(len(X), min(60000, len(X)), replace=False)] - mu, full_matrices=False); P = Vt[:a.pca].astype(np.float32); print("PCA 分散", float((S[:a.pca] ** 2).sum() / (S ** 2).sum()), flush=True)
    Pt = torch.as_tensor(P, device=dev); mut = torch.as_tensor(mu, device=dev); W = np.zeros((N, G, G, a.pca), np.float16); S8 = np.zeros((N, 8), np.float32); Y = np.zeros((N, 3), np.float32); T = np.zeros(N, np.int32); E = np.zeros(N, bool); cur = None; buf = []; t0 = time.time()
    def flush():
        if not buf: return
        w = (enc(np.stack([b[1] for b in buf])) - mut) @ Pt.T; W[[b[0] for b in buf]] = w.reshape(len(buf), G, G, -1).cpu().numpy().astype(np.float16); buf.clear()
    for n, (i, j) in enumerate(idx):
        if cur != i: zw = np.load(fs[i], allow_pickle=True)["w"]; cur = i
        s, y = st[i]; buf.append((n, dec(zw[j]))); S8[n] = s[j]; Y[n] = y[j, :3] if a.mode == "pick" else y[j, 3:6]; nm = fs[i].split("/")[-1]; T[n] = names.index(re.sub(r"_\d+\.npz$", "", nm)); E[n] = int(nm.split("_")[-1][:-4]) % 1000 == 5
        if len(buf) == 32: flush()
        if n % 3200 == 0: print(n, f"{n/(time.time()-t0+1e-3):.0f} コマ/秒", flush=True)
    flush(); np.savez(a.out, W=W, S=S8, Y=Y, T=T, E=E, P=P, mu=mu); print("NEAR_FEATS_DONE", N, flush=True)

class NRef(nn.Module):
    def __init__(s, d=32, w=64, dc=11, G=32, p=.1):
        super().__init__(); s.w = Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.m = nn.Sequential(nn.Dropout(p), nn.Linear(n + dc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
    def forward(s, w, c): return s.m(torch.cat([s.w(w, c), c], 1))

def train():
    ZS = [np.load(f) for f in a.feats.split(",")]; Z = ZS[0]; W = np.concatenate([z["W"] for z in ZS]); S8 = np.concatenate([z["S"] for z in ZS]); Y = np.concatenate([z["Y"] for z in ZS]) * 10; T = np.concatenate([z["T"] for z in ZS]); E = np.concatenate([z["E"] for z in ZS]); SRC = np.concatenate([np.full(len(z["T"]), i) for i, z in enumerate(ZS)])   # ★ 11/12 2 つ目以降の特徴ファイル(同じ射影で抽出した追加分)は課題ごと学習に入れ、別 init(ep 5)だけ検証に回す
    sc = float(W[::7].astype(np.float32).std()); G = W.shape[1]   # ★ 11/12 W は float16 のまま持ち、束ごとに割る(6.5GB → 3.3GB)
    if a.noabs: S8[:, :3] = 0
    va = (T % 8 == 0) & (SRC == 0); it = np.where(~va & ~E)[0]; iv = np.where(va)[0]; ib = np.where(~va & E & (SRC == 0))[0]; ix2 = np.where(E & (SRC > 0))[0]; print("学習", len(it), "課題外", len(iv), "別init", len(ib), "追加の別init", len(ix2), flush=True)
    sig = np.array([a.nh, a.nh, a.nz], np.float32) * 10; rng = np.random.default_rng(1); NV = {k: rng.normal(0, 1, (len(v), 3)).astype(np.float32) * sig for k, v in (("v", iv), ("b", ib), ("x", ix2))}
    mu = S8[it].mean(0); sd = np.where(S8[it].std(0) < 1e-3, 1.0, S8[it].std(0))
    if a.noabs: mu[:3] = 0; sd[:3] = 1e6   # 推論側(mini3.Sense・提出サーバ)は (状態 − mu) / sd をそのまま計算する → コードを変えずに絶対位置が 0 になる
    def batch(ix, nz):
        pr = Y[ix] + nz; c = np.concatenate([(S8[ix] - mu) / sd, pr], 1); return torch.as_tensor(W[np.sort(ix)].astype(np.float32) / sc, device=dev).permute(0, 3, 1, 2)[torch.as_tensor(np.argsort(np.argsort(ix)), device=dev)], torch.as_tensor(c.astype(np.float32), device=dev), torch.as_tensor(pr, device=dev), torch.as_tensor(Y[ix], device=dev)
    m = NRef(W.shape[-1], G=G).to(dev); print("パラメータ", sum(p.numel() for p in m.parameters()), flush=True); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(it) // a.batch), pct_start=.05); best = 9e9
    def val(ix, nz):
        m.eval(); P = []
        with torch.no_grad():
            for j in range(0, len(ix), 256): w, c, pr, _ = batch(ix[j:j + 256], nz[j:j + 256]); P.append((m(w, c) + pr).cpu().numpy())
        P = np.concatenate(P); e = np.linalg.norm(P[:, :2] - Y[ix, :2], axis=1) * 10; b = np.linalg.norm(nz[:, :2], axis=1) * 10; ez = np.abs(P[:, 2] - Y[ix, 2]) * 10
        return float(np.median(e)), f"[{len(ix)}] 水平 中央 {np.median(e):.2f}cm 5mm内 {(e<.5).mean():.2f} 1cm内 {(e<1).mean():.2f}(見当 中央 {np.median(b):.2f} 5mm内 {(b<.5).mean():.2f}) 高さ 中央 {np.median(ez):.2f}"
    for ep in range(a.epochs):
        rng.shuffle(it); m.train(); run = n = 0; t1 = time.time()
        for j in range(0, len(it) - a.batch + 1, a.batch):
            ix = it[j:j + a.batch]; w, c, pr, y = batch(ix, rng.normal(0, 1, (len(ix), 3)).astype(np.float32) * sig); d = (m(w, c) + pr - y).abs(); los = torch.where(d < .05, 10 * d * d, d - .025).mean(); opt.zero_grad(); los.backward(); opt.step(); sch.step(); run += los.item(); n += 1
        q, s1 = val(iv, NV["v"]); _, s2 = val(ib, NV["b"]); print(f"周 {ep+1} 損失 {run/n:.4f} {time.time()-t1:.0f}秒\n  課題外 {s1}\n  別init {s2}" + (f"\n  追加の別init {val(ix2, NV[chr(120)])[1]}" if len(ix2) else ""), flush=True)
        if q < best: best = q; torch.save(dict(net={k: v.cpu() for k, v in m.state_dict().items()}, mu=mu, sd=sd, sc=sc, d=W.shape[-1], G=G, P=Z["P"], pmu=Z["mu"], size=a.size, epoch=ep + 1, mode=a.mode), a.out)
    print("NEAR_REF_DONE", best, flush=True)

feats() if a.cmd == "feats" else train()

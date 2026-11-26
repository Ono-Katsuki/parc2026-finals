#!/usr/bin/env python3
"""★ 11/06 DINO のパッチ特徴の上の小さな補正器(dino_feats.py の出力を読む)。usage: refine_dino.py --feats F.npz --out R.pt --epochs 20"""
import argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
class Stream(nn.Module):
    def __init__(s, d, w, dc, G=18):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(d + 2, w, 1), nn.GELU(), nn.Conv2d(w, w, 3, 1, 1), nn.GELU()); s.film = nn.Linear(dc, 2 * w); s.b = nn.Sequential(nn.Conv2d(w, w, 3, 1, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w // 2, 1), nn.Flatten())
        g = torch.linspace(-1, 1, G); s.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, x, c):
        h = s.a(torch.cat([x, s.xy.expand(len(x), -1, -1, -1)], 1)); g, b = s.film(c).chunk(2, 1); return s.b(h * (1 + g[:, :, None, None]) + b[:, :, None, None])
class DRef(nn.Module):
    def __init__(s, d=32, w=64, dc=14, p=.1, G=18):
        super().__init__(); s.w = Stream(d, w, dc, G); s.f = Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.drop = nn.Dropout(p); s.m = nn.Sequential(nn.Linear(2 * n + dc, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, 256), nn.GELU()); s.o = nn.Linear(256, 7)
    def forward(s, f, w, c): return s.o(s.m(torch.cat([s.drop(s.w(w, c)), s.drop(s.f(f, c)), c], 1)))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feats"); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--drop", type=float, default=.1); ap.add_argument("--abs", action="store_true"); a = ap.parse_args(); dev = "mps"; t0 = time.time()
    ZS = [np.load(f) for f in a.feats.split(",")]; Z = ZS[0]; F = np.concatenate([z["F"] for z in ZS]); W = np.concatenate([z["W"] for z in ZS]); C = np.concatenate([z["C"] for z in ZS]); Y = np.concatenate([z["Y"] for z in ZS]) * 10; L = np.concatenate([z["L"] for z in ZS]); T = np.concatenate([z["T"] for z in ZS]); E = np.concatenate([z["E"] for z in ZS]); SRC = np.concatenate([np.full(len(z["T"]), i) for i, z in enumerate(ZS)]); print("読み込み", F.shape, f"{time.time()-t0:.0f}秒", flush=True)   # ★ 11/12 複数の特徴ファイル(2 つ目以降 = 同じ射影の追加分。課題ごと学習に入れ、別 init だけ検証)。F・W は float16 のまま持ち束ごとに割る
    sc = float(F[::7].astype(np.float32).std()); va = (T % 8 == 0) & (SRC == 0); it = np.where(~va & ~E)[0]; iv0 = np.where(va)[0]; ib = np.where(~va & E & (SRC == 0))[0]; ix2 = np.where(E & (SRC > 0))[0]; mu = C[it].mean(0); sd = C[it].std(0) + 1e-6; mt = torch.as_tensor(mu, device=dev); st = torch.as_tensor(sd, device=dev)
    m = DRef(F.shape[-1], p=a.drop, G=F.shape[1]).to(dev); print("パラメータ", sum(p.numel() for p in m.parameters()), flush=True); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(it) // a.batch), pct_start=.05); best = 9e9
    def batch(ix): return torch.as_tensor(F[ix].astype(np.float32) / sc, device=dev).permute(0, 3, 1, 2), torch.as_tensor(W[ix].astype(np.float32) / sc, device=dev).permute(0, 3, 1, 2), (torch.as_tensor(C[ix], device=dev) - mt) / st, torch.as_tensor(Y[ix], device=dev), torch.as_tensor(L[ix], device=dev), torch.as_tensor(C[ix, 8:14], device=dev) * (0.0 if a.abs else 1.0)
    def val(iv):
        m.eval(); P = []
        with torch.no_grad():
            for j in range(0, len(iv), 256): f, w, c, _, _, pz = batch(iv[j:j + 256]); o = m(f, w, c); o[:, :6] += pz; P.append(o.cpu().numpy())
        P = np.concatenate(P); y = Y[iv]; d = np.linalg.norm(y[:, :3], axis=1); pr = np.linalg.norm(C[iv, 8:11] - y[:, :3], axis=1); nr = (d < 1) & (pr < .6) & (L[iv] < .5); e = np.linalg.norm((P[:, :2] - y[:, :2])[nr], axis=1) * 10; b = np.linalg.norm((C[iv, 8:10] - y[:, :2])[nr], axis=1) * 10
        return float(np.median(e)), f"近・未把持[{nr.sum()}] 水平 中央 {np.median(e):.2f} 見当 {np.median(b):.2f} 2cm内 {(e<2).mean():.2f}(見当 {(b<2).mean():.2f}) | 全 {np.median(np.linalg.norm(P[:,:3]-y[:,:3],axis=1))*10:.1f} 遠(20cm〜) {np.median(np.linalg.norm((P[:,:3]-y[:,:3])[d>=2],axis=1))*10:.1f} 見当 {np.median(pr[d>=2])*10:.1f} | 置き場所 {np.median(np.linalg.norm(P[:,3:6]-y[:,3:6],axis=1))*10:.1f} 見当 {np.median(np.linalg.norm(C[iv,11:14]-y[:,3:6],axis=1))*10:.1f} | 持ち上げ {((P[:,6]>0)==(L[iv]>.5)).mean():.3f}"
    for ep in range(a.epochs):
        np.random.shuffle(it); m.train(); run = n = 0; t1 = time.time()
        for j in range(0, len(it) - a.batch + 1, a.batch):
            f, w, c, y, l, pz = batch(it[j:j + a.batch]); o = m(f, w, c); dd = (o[:, :6].contiguous() + pz - y).abs(); los = torch.where(dd < .1, 5 * dd * dd, dd - .05).mean() + .3 * Fn.binary_cross_entropy_with_logits(o[:, 6], l); opt.zero_grad(); los.backward(); opt.step(); sch.step(); run += los.item(); n += 1
        q, s1 = val(iv0); _, s2 = val(ib); print(f"周 {ep+1} 損失 {run/n:.4f} {time.time()-t1:.0f}秒\n  課題外 {s1}\n  別init {s2}" + (f"\n  追加の別init {val(ix2)[1]}" if len(ix2) else ""), flush=True)
        if q < best: best = q; torch.save(dict(net={k: v.cpu() for k, v in m.state_dict().items()}, mu=mu, sd=sd, sc=sc, d=F.shape[-1], G=F.shape[1], P=Z["P"], pmu=Z["mu"], epoch=ep + 1, residual=not a.abs), a.out)
    print("REFINE_DINO_DONE", best, flush=True)

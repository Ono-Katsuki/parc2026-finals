#!/usr/bin/env python3
"""★ 11/06 補正器: 手首と正面の画面 + 手先の状態 + 最初の見当(Qwen)→ 物の今の位置・置き場所の手先からの差 + 持ち上がったか。課題単位で 1/8 を分けて確かめる。
   usage: refine_train.py --data D1,D2 --out R.pt --epochs 25"""
import argparse, glob, io, re, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--width", type=int, default=32); ap.add_argument("--drop", type=float, default=.2); ap.add_argument("--far-keep", type=float, default=.3)

class Stream(nn.Module):
    def __init__(s, w, dc):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(5, w, 5, 2, 2), nn.GELU(), nn.Conv2d(w, 2 * w, 3, 2, 1), nn.GELU(), nn.Conv2d(2 * w, 3 * w, 3, 2, 1), nn.GELU()); s.film = nn.Linear(dc, 6 * w)
        s.b = nn.Sequential(nn.Conv2d(3 * w, 4 * w, 3, 2, 1), nn.GELU(), nn.Conv2d(4 * w, 4 * w, 3, 2, 1), nn.GELU(), nn.Conv2d(4 * w, w, 1), nn.Flatten())
        g = torch.linspace(-1, 1, 128); s.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, x, c):
        h = s.a(torch.cat([x, s.xy.expand(len(x), -1, -1, -1)], 1)); g, b = s.film(c).chunk(2, 1); h = h * (1 + g[:, :, None, None]) + b[:, :, None, None]; return s.b(h)

class Refiner(nn.Module):
    def __init__(s, w=32, dc=14, p=0.0):
        super().__init__(); s.w = Stream(w, dc); s.f = Stream(w, dc); s.drop = nn.Dropout(p); s.m = nn.Sequential(nn.Linear(2 * 16 * w + dc, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, 256), nn.GELU()); s.o = nn.Linear(256, 7)
    def forward(s, f, w, c):   # f,w: 0-1 の BCHW、c: 状態 8(正規化前)+ 見当の差 6(10cm 単位)
        return s.o(s.m(torch.cat([s.drop(s.w(w, c)), s.drop(s.f(f, c)), c], 1)))

def cond(st, prior):   # st: 状態 8(先頭 3 が手先の位置)、prior: 物と置き場所の見当の世界座標 6
    e = st[:, :3]; return np.concatenate([st, (prior[:, :3] - e) * 10, (prior[:, 3:6] - e) * 10], 1).astype(np.float32)

if __name__ == "__main__":
    a = ap.parse_args(); dev = "mps" if torch.backends.mps.is_available() else "cpu"; fs = [f for d in a.data.split(",") for f in sorted(glob.glob(d + "/*.npz"))]; names = sorted({re.sub(r"_\d+\.npz$", "", f.split("/")[-1]) for f in fs}); t0 = time.time()
    dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"), np.uint8)
    F, W, C, Y, L, T, E = [], [], [], [], [], [], []
    for f in fs:
        z = np.load(f, allow_pickle=True); ky = np.where((np.linalg.norm(z["y"][:, :3], axis=1) < .3) | (z["l"] > .5) | (np.random.rand(len(z["l"])) < a.far_keep))[0]; zf = z["f"]; zw = z["w"]; F += [dec(zf[i]) for i in ky]; W += [dec(zw[i]) for i in ky]; C.append(cond(z["s"], z["p"])[ky]); Y.append(z["y"][ky]); L.append(z["l"][ky]); T += [names.index(re.sub(r"_\d+\.npz$", "", f.split("/")[-1]))] * len(ky); E += [int(f.split("_")[-1][:-4]) % 1000 == 5] * len(ky)
    F = np.stack(F); W = np.stack(W); C = np.concatenate(C); Y = np.concatenate(Y) * 10; L = np.concatenate(L); T = np.array(T); print(f"試行 {len(fs)} 課題 {len(names)} コマ {len(F)} 読み込み {time.time()-t0:.0f}秒", flush=True)
    E = np.array(E); va = T % 8 == 0; vb = (~va) & E; it = np.where(~va & ~E)[0]; iv = np.where(va)[0]; ib = np.where(vb)[0]; mu = C[it].mean(0); sd = C[it].std(0) + 1e-6
    m = Refiner(a.width, p=a.drop).to(dev); print("パラメータ", sum(p.numel() for p in m.parameters()), flush=True); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4); nst = a.epochs * (len(it) // a.batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=nst, pct_start=.05)
    last = {}; iv_all = iv; best = 9e9; mu_t, sd_t = torch.as_tensor(mu, device=dev), torch.as_tensor(sd, device=dev)
    def batch(ix, aug):
        f = torch.as_tensor(F[ix], device=dev).permute(0, 3, 1, 2).float() / 255; w = torch.as_tensor(W[ix], device=dev).permute(0, 3, 1, 2).float() / 255; c = (torch.as_tensor(C[ix], device=dev) - mu_t) / sd_t
        if aug:
            for v in (f, w): v.mul_(.8 + .4 * torch.rand(len(ix), 3, 1, 1, device=dev)).add_(.1 * (torch.rand(len(ix), 3, 1, 1, device=dev) - .5)).clamp_(0, 1)
        return f, w, c, torch.as_tensor(Y[ix], device=dev), torch.as_tensor(L[ix], device=dev)
    def val(iv=None):
        iv = iv_all if iv is None else iv; m.eval(); P = []
        with torch.no_grad():
            for j in range(0, len(iv), 256): f, w, c, _, _ = batch(iv[j:j + 256], False); P.append(m(f, w, c).cpu().numpy())
        P = np.concatenate(P); y = Y[iv]; d = np.linalg.norm(y[:, :3], axis=1); er = np.linalg.norm(P[:, :3] - y[:, :3], axis=1); pr = np.linalg.norm(C[iv, 8:11] - y[:, :3], axis=1); et = np.linalg.norm(P[:, 3:6] - y[:, 3:6], axis=1); ptt = np.linalg.norm(C[iv, 11:14] - y[:, 3:6], axis=1); s = ""
        for nm, q in (("全", d >= 0), ("<10cm", d < 1), ("<20cm", (d >= 1) & (d < 2)), ("遠", d >= 2)):
            if q.any(): s += f" {nm}[{q.sum()}] 補正 {np.median(er[q])*10:.1f} 見当 {np.median(pr[q])*10:.1f}"
        nr = (d < 1) & (pr < .6); last["near"] = float(np.median(np.linalg.norm((P[:, :2] - y[:, :2])[nr], axis=1))) * 10 if nr.any() else 9e9; s += f" 近+見当6cm内[{nr.sum()}] 水平 {last['near']:.1f} 見当水平 {np.median(np.linalg.norm((C[iv, 8:10] - y[:, :2])[nr], axis=1))*10:.1f}"
        return s + f" | 置き場所 補正 {np.median(et)*10:.1f} 見当 {np.median(ptt)*10:.1f} | 持ち上げ正解 {((P[:,6]>0)==(L[iv]>.5)).mean():.3f} 陽性{L[iv].mean():.2f}"
    for ep in range(a.epochs):
        np.random.shuffle(it); m.train(); run = 0; n = 0; t1 = time.time()
        for j in range(0, len(it) - a.batch + 1, a.batch):
            f, w, c, y, l = batch(it[j:j + a.batch], True); o = m(f, w, c); dd = (o[:, :6].contiguous() - y).abs(); los = torch.where(dd < .1, 5 * dd * dd, dd - .05).mean() + .3 * Fn.binary_cross_entropy_with_logits(o[:, 6], l); opt.zero_grad(); los.backward(); opt.step(); sch.step(); run += los.item(); n += 1
        print(f"周 {ep+1} 損失 {run/n:.4f} {time.time()-t1:.0f}秒 cm 課題外:{val()}", flush=True); nb = last["near"]; print(f"   同じ課題の別 init:{val(ib)}", flush=True)
        if nb < best: best = nb; torch.save(dict(net={k: v.cpu() for k, v in m.state_dict().items()}, mu=mu, sd=sd, width=a.width, epoch=ep + 1), a.out)
    print("REFINE_TRAIN_DONE", flush=True)

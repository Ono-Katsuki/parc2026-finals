#!/usr/bin/env python3
"""★ 11/14 頭に什器の型(押す・鉤で引く・弧でなぞる)を足す続きの学習。入力 40 → 44(末尾 = 型 3 ビット + 手首の向きの残り)。
   元の頭(40 次元)の 1 層目に 0 の列を足して始める → 掴んで置く型(末尾 4 つが 0)の出力は始めは元と同じ。掴んで置く型の手本(0 詰め)と什器の手本を混ぜて回す。
   usage: fxtrain.py --base mini27/head_c2.pt --old D1,D2,... --fx F1,F2 --head out.pt [--steps 8000] [--fxfrac .25] [--lr 3e-4]"""
import argparse, re, sys, time
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--old"); ap.add_argument("--fx"); ap.add_argument("--head"); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--fxfrac", type=float, default=.25); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--bs", type=int, default=512)
a = ap.parse_args(); DEV = "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(0); np.random.seed(0)
def load(dirs, d):
    X, Y, ti, ep, names = [], [], [], [], {}
    for p in (p for dd in dirs.split(",") if dd for p in sorted(Path(dd).glob("*.npz"))):
        z = np.load(p); x = z["x"].astype(np.float32); assert x.shape[1] in (40, d), (p, x.shape)
        if x.shape[1] < d: x = np.concatenate([x, np.zeros((len(x), d - x.shape[1]), np.float32)], 1)
        X.append(x); Y.append(z["y"].astype(np.float32)); ti += [names.setdefault(re.sub(r"_\d+$", "", p.stem), len(names))] * len(x); ep += [int(re.search(r"_(\d+)$", p.stem).group(1))] * len(x)
    return np.concatenate(X), np.concatenate(Y), np.array(ti), np.array(ep), len(names)
H = torch.load(a.base, weights_only=False, map_location="cpu"); d0 = H["d_in"]; D = d0 + 4; assert d0 == 40
Xo, Yo, _, _, no = load(a.old, D); Xf, Yf, tf, ef_, nf = load(a.fx, D); assert Xf.shape[1] == D
print(f"掴んで置く型 コマ {len(Xo)}(課題 {no}、回転ラベルの最大 {np.abs(Yo[:, 3:6]).max():.3f}) 什器 コマ {len(Xf)}(課題 {nf}) 次元 {D}", flush=True)
mu = np.r_[H["mu"], np.zeros(4, np.float32)].astype(np.float32); sd = np.r_[H["sd"], np.ones(4, np.float32)].astype(np.float32)
net = M.make_head(D, H["hidden"]); sdict = {k: v.clone() for k, v in H["net"].items()}; w0 = torch.zeros(H["hidden"], D); w0[:, :d0] = sdict["0.weight"]; sdict["0.weight"] = w0; net.load_state_dict(sdict); net = net.to(DEV)
va = ef_ % 8 == 0; T = lambda x: torch.as_tensor(x, device=DEV)   # 什器は ep の番号で分ける(8 本に 1 本を学習外に)
mu_t, sd_t = T(mu), T(sd); N = lambda x: (T(x) - mu_t) / sd_t; Xf_t = N(Xf); Yf_t = T(Yf); itf = np.where(~va)[0]; nfx = int(a.bs * a.fxfrac)   # 掴んで置く型は CPU に置いたまま(メモリ)
pf = 1.0 / np.bincount(tf[itf], minlength=nf)[tf[itf]]; pf /= pf.sum()   # 什器は課題ごとに同じ重み(長いエピソードの課題に寄らない)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); t0 = time.time(); ro = rf = 0.0
for s in range(a.steps):
    bo = np.random.randint(0, len(Xo), a.bs - nfx); bf = T(itf[np.random.choice(len(itf), nfx, p=pf)]); xb = torch.cat([N(Xo[bo]), Xf_t[bf]]); yb = torch.cat([T(Yo[bo]), Yf_t[bf]])
    l = (net(xb + .02 * torch.randn_like(xb)) - yb).abs().mean(1); lo = l[:a.bs - nfx].mean(); lf = l[a.bs - nfx:].mean(); loss = (1 - a.fxfrac) * lo + a.fxfrac * lf; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); ro = .99 * ro + .01 * lo.item(); rf = .99 * rf + .01 * lf.item()
    if (s + 1) % 1000 == 0: print(f"  step {s+1} 掴んで置く {ro:.4f} 什器 {rf:.4f} {time.time()-t0:.0f}秒", flush=True)
net.eval()
with torch.no_grad():
    i = np.random.randint(0, len(Xo), 200000); eo = (net(N(Xo[i])) - T(Yo[i])).abs().mean().item(); ef = (net(Xf_t) - Yf_t).abs().mean(1).cpu().numpy()
    for k in range(nf): print(f"  什器 課題 {k} コマ {(tf == k).sum()} 学習 {ef[(tf == k) & ~va].mean():.4f} 学習外 {ef[(tf == k) & va].mean():.4f}", flush=True)
    print(f"終わり 掴んで置く {eo:.4f} 什器 学習 {ef[~va].mean():.4f} 学習外の ep {ef[va].mean() if va.any() else float('nan'):.4f}", flush=True)
torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, mu=mu, sd=sd, d_in=D, hidden=H["hidden"]), a.head); print("FXTRAIN_DONE", flush=True)

#!/usr/bin/env python3
"""★ 11/18 Jev 化の見極め 3(ユーザーの指示)。jevq2 の取り置き特徴 feat2.npz で、回帰でなく分類として学習する。
   (c) 座標の直前の位置 → 行 128 分類 + 列 128 分類(正解のまわり σ=1.5px のぼかしラベル、読み出しは期待値)
   (d) 指し示す頭を分類で: 画像トークン 196 個のどれか(正解の位置に近いほど重いぼかしラベル)+ トークン内のずれ
   usage: jevq3.py   印 JEVQ3_DONE"""
import numpy as np, torch
F = torch.nn.functional; dev = "mps"; z = np.load("work/t3lite/jevq/feat2.npz"); Qt, Kt, Yt, Qv, Kv, Yv = (z[k] for k in ("Qt", "Kt", "Yt", "Qv", "Kv", "Yv")); LQ = [14, 18, 22]; LK = [14, 22]
def rep(nm, p, pt): e = np.linalg.norm(p - Yv, axis=1); et = np.linalg.norm(pt - Yt, axis=1); print(f"{nm}: 学習外 中央 {np.median(e):.1f}px 3px 以内 {(e < 3).mean():.2f} 10px 超 {(e > 10).mean():.2f} | 学習 中央 {np.median(et):.1f}px", flush=True)
ar = torch.arange(128, device=dev).float(); Yd = torch.tensor(Yt).to(dev).clamp(0, 127)
soft = lambda y: torch.softmax(-(ar[None] - y[:, None]) ** 2 / (2 * 1.5 ** 2), -1)
for k, l in enumerate(LQ):
    X = torch.tensor(Qt[:, k]).float(); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Xv = ((torch.tensor(Qv[:, k]).float() - mu) / sd).to(dev)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(512, 256)).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    for ep in range(150):
        net.train(); ix = torch.randperm(len(X), device=dev)
        for j in range(0, len(X), 64):
            b = ix[j:j + 64]; o = net(X[b]); loss = -(soft(Yd[b, 0]) * F.log_softmax(o[:, :128], -1)).sum(-1).mean() - (soft(Yd[b, 1]) * F.log_softmax(o[:, 128:], -1)).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); dec = lambda o: torch.stack([(torch.softmax(o[:, :128], -1) * ar).sum(-1), (torch.softmax(o[:, 128:], -1) * ar).sum(-1)], 1).cpu().numpy()
    with torch.no_grad(): rep(f"(c) 直前の位置 層 {l} 行・列の分類", dec(net(Xv)), dec(net(X)))
g = int(round(Kt.shape[2] ** .5)); cc = (torch.arange(g, dtype=torch.float32) + .5) / g * 128
GR = torch.stack(torch.meshgrid(cc, 128 - cc, indexing="ij"), -1).reshape(-1, 2).to(dev)   # 各トークンの中心 (r, c)[px](Qwen が見るのは raw[::-1, ::-1]、jevq2.py と同じ対応)
class Ptr(torch.nn.Module):
    def __init__(s, dq, dk, d=128):
        super().__init__(); s.q = torch.nn.Sequential(torch.nn.Linear(dq, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.k = torch.nn.Sequential(torch.nn.Linear(dk, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.o = torch.nn.Linear(2 * d, 2); s.t = torch.nn.Parameter(torch.tensor(3.))
    def forward(s, q, k):
        qq = s.q(q); kk = s.k(k); lg = s.t.exp() * torch.einsum("bd,bnd->bn", F.normalize(qq, dim=-1), F.normalize(kk, dim=-1)); w = torch.softmax(lg, -1)
        return lg, w @ GR + 6 * torch.tanh(s.o(torch.cat([qq, torch.einsum("bn,bnd->bd", w, kk)], -1)))
for kq, lq in enumerate(LQ):
    for kk_, lk in enumerate(LK):
        X = torch.tensor(Qt[:, kq]).float(); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Xv = ((torch.tensor(Qv[:, kq]).float() - mu) / sd).to(dev)
        K = torch.tensor(Kt[:, kk_]).float(); km, ks = K.mean((0, 1)), K.std((0, 1)) + 1e-6; K = ((K - km) / ks).to(dev); Kv_ = ((torch.tensor(Kv[:, kk_]).float() - km) / ks).to(dev)
        net = Ptr(X.shape[1], K.shape[2]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
        for ep in range(80):
            net.train(); ix = torch.randperm(len(X), device=dev)
            for j in range(0, len(X), 64):
                b = ix[j:j + 64]; lg, p = net(X[b], K[b]); tg = torch.softmax(-((GR[None] - Yd[b][:, None]) ** 2).sum(-1) / (2 * 5.0 ** 2), -1)
                loss = -(tg * F.log_softmax(lg, -1)).sum(-1).mean() + F.smooth_l1_loss(p / 128, Yd[b] / 128, beta=.02) * 20; opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): rep(f"(d) 指し示す頭(分類) 問い 層 {lq} / 画像 層 {lk}", net(Xv, Kv_)[1].cpu().numpy(), torch.cat([net(X[j:j + 256], K[j:j + 256])[1] for j in range(0, len(X), 256)]).cpu().numpy())
        del K, Kv_
print("JEVQ3_DONE", flush=True)

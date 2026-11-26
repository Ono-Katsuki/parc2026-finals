#!/usr/bin/env python3
"""★ 11/24 hnet: 指の幅・自分の指の指令・手の高さの直近 8 step と浮きの読み lf → 「持っている」の確率。正解は本当の物の位置から(build.py)。
   学習は c951・d951 の回だけ、off951・u951 の回は検証(通しの対と同じ init なので学習に入れない)。usage: train.py <ds.npz> <out.pt>"""
import sys, numpy as np, torch
z = np.load(sys.argv[1]); F, Y, H, G, keys = z["F"], z["Y"], z["H"], z["G"], z["keys"]
ho = np.array(["off951" in k or "u951" in k for k in keys]); te = ho[G]; tr = ~te
mu = F[tr].mean(0); sd = F[tr].std(0) + 1e-6
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
PREV = "prev" in sys.argv[3:] if len(sys.argv) > 3 else False
Xt = torch.tensor((F[tr] - mu) / sd); Yt = torch.tensor(Y[tr], dtype=torch.float32)
if PREV: mu[-1], sd[-1] = 0.0, 1.0; Xt = torch.tensor((F[tr] - mu) / sd)
Xv = torch.tensor((F[te] - mu) / sd); Yv = Y[te]; Hv = H[te]
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); bs = 1024
for ep in range(20 if PREV else 30):
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), bs):
        b = perm[i:i + bs]; xb = Xt[b]
        if PREV:   # 直前の判定に 5% の取り違えを混ぜる(サーバでは網自身の出力なので、間違いからも戻れるように)
            xb = xb.clone(); fl = torch.rand(len(xb)) < .05; xb[fl, -1] = 1.0 - xb[fl, -1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xb)[:, 0], Yt[b], pos_weight=torch.tensor(float(__import__('os').environ.get('HN_PW', 1)))); opt.zero_grad(); loss.backward(); opt.step()
    if ep % 5 == 4 and (not PREV or ep >= 14):
        with torch.no_grad():
            if PREV:   # 検証は閉ループ: 直前の判定に網自身の出力を入れて回ごとに順に
                Xs = (F[te] - mu) / sd; p = np.zeros(len(Xs), int); gv = G[te]
                for g in np.unique(gv):
                    ix = np.where(gv == g)[0]; pv = 0.0
                    for i in ix: x = Xs[i].copy(); x[-1] = pv; pv = float(net(torch.tensor(x[None]))[0, 0] > 0); p[i] = int(pv)
            else: p = (net(Xv)[:, 0] > 0).numpy().astype(int)
        print(f"ep{ep} loss {loss.item():.4f} | 検証 一致 {(p == Yv).mean():.4f}(手書き {(Hv == Yv).mean():.4f})| 網=1 の正しさ {Yv[p == 1].mean():.3f}(手書き {Yv[Hv == 1].mean():.3f})| 本当 1 の拾い {p[Yv == 1].mean():.3f}(手書き {Hv[Yv == 1].mean():.3f})", flush=True)
print("学習 step", int(tr.sum()), "検証 step", int(te.sum()))
torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "K": 8, "d": int(F.shape[1]), "prev": bool(PREV)}, sys.argv[2])

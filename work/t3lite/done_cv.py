#!/usr/bin/env python3
"""★ 11/20 「終わり」の出力の入力と正解の作り方を、学習外の課題(課題名で 5 分割)で比べる。手本 = done_d/{dc_off,dc_3,dc_tr}(x・y・g)。
   正解: 区間(聞き直しの回数が同じ)ごとに「物が置き先から 6cm 以内 かつ 手先と物の距離 > 区間の最小 + 3cm」になったコマから区間の終わりまで = 1(なり始め 4 コマは数えない)。
         聞き直した時点でもう置いてある区間(残りが無い)は数えない(頭の入力からは分からない・発火しても立ち上がりにならない)。
   履歴 = 自分の出した指の指令の「閉じるの累計(上限 50)」「最後の閉じるからの step(上限 40)」。聞き直しで 0 に戻す。 usage: done_cv.py"""
import numpy as np, re, zlib, torch
from pathlib import Path
torch.manual_seed(0); np.random.seed(0)
def label(g, near=.06, away=.03, lag=4):
    lab = np.zeros(len(g), np.float32)
    for q in np.unique(g[:, 4]):
        i = np.where(g[:, 4] == q)[0]; d = g[i, 2]; on = (g[i, 0] < near) & (d > d.min() + away) & (np.arange(len(i)) > int(np.argmin(d)))
        if g[i[0], 0] < near and q > 0: lab[i] = -1; continue
        if on.any(): k = int(np.argmax(on)); lab[i[k:]] = 1; lab[i[k:k + lag]] = -1
    return lab
def hist(y6, nrq):
    f = np.zeros((len(y6), 2), np.float32); ncl = 0; since = 40
    for t in range(len(y6)):
        if t and nrq[t] != nrq[t - 1]: ncl = 0; since = 40
        f[t] = [min(ncl, 50) / 50, min(since, 40) / 40]
        if y6[t] > 0: ncl += 1; since = 0
        else: since += 1
    return f
def load(dirs=("dc_off", "dc_3", "dc_tr")):
    X, L, EP, NM, G, Hh = [], [], [], [], [], []; ne = 0
    for dd in dirs:
        for p in sorted(Path("work/t3lite/done_d/" + dd).glob("*.npz")):
            z = np.load(p); x = z["x"].astype(np.float32); g = z["g"]; n = min(len(x), len(g)); X.append(x[:n]); L.append(label(g[:n])); G.append(g[:n]); Hh.append(hist(z["y"][:n, 6], g[:n, 4])); EP += [ne] * n; NM += [re.sub(r"_\d+$", "", p.stem)] * n; ne += 1
    return np.concatenate(X), np.concatenate(L), np.concatenate(G), np.concatenate(Hh), np.array(EP), np.array(NM)
def fit(feat, L, it, hid, steps=3000):
    pos = it[L[it] == 1]; neg = it[L[it] == 0]; mu = feat[it].mean(0); sd = feat[it].std(0) + 1e-6; Xn = torch.tensor((feat - mu) / sd, dtype=torch.float32); Lt = torch.tensor(L)
    net = torch.nn.Sequential(torch.nn.Linear(feat.shape[1], hid), torch.nn.GELU(), torch.nn.Linear(hid, hid), torch.nn.GELU(), torch.nn.Linear(hid, 1)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    for s in range(steps):
        b = torch.tensor(np.r_[np.random.choice(pos, 256), np.random.choice(neg, 768)]); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xn[b] + .05 * torch.randn(len(b), feat.shape[1]))[:, 0], Lt[b]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return net, mu, sd, net(Xn)[:, 0].numpy()
def score(fire, L, G, EP, va):
    pre = hit = tot = nseg = 0; lags = []
    for e in np.unique(EP[va]):
        i = np.where(EP == e)[0]
        for q in np.unique(G[i, 4]):
            j = i[G[i, 4] == q]; l = L[j]; fr = fire[j]
            if (l == -1).all(): continue
            nseg += 1
            if (l != 0).any():
                k = int(np.argmax(l != 0)); pre += bool(fr[:max(0, k - 8)].any()); tot += 1; h = bool(fr[k:k + 15].any()); hit += h
                if h: lags.append(int(np.argmax(fr[k:])))
            else: pre += bool(fr.any())
    return nseg, pre, tot, hit, (~fire[va & (L == 0)]).mean(), fire[va & (L == 1)].mean()
if __name__ == "__main__":
    X, L, G, Hh, EP, NM = load(); print("コマ", len(X), "1:", (L == 1).sum(), "数えない:", (L < 0).sum())
    for name, feat, hid in [("x(40)", X, 64), ("x + 履歴 2", np.c_[X, Hh], 64), ("履歴 2 だけ", Hh, 8), ("手の状態 + 置き先 + 旗 + 履歴", np.c_[X[:, 3:8], X[:, 11:14], X[:, 37:40], Hh], 32)]:
        res = []
        for fold in range(5):
            va = np.array([zlib.crc32(n.encode()) % 5 == fold for n in NM]); _, _, _, o = fit(feat, L, np.where(~va & (L >= 0))[0], hid); res.append(score(o > 0, L, G, EP, va))
        r = np.array(res); print(name, "学習外 5 分割の合計: 区間 %d 早すぎ %d | 終わり %d 中 15 コマ以内に発火 %d | 0 側 %.4f 1 側 %.4f" % (r[:, 0].sum(), r[:, 1].sum(), r[:, 2].sum(), r[:, 3].sum(), r[:, 4].mean(), r[:, 5].mean()), flush=True)

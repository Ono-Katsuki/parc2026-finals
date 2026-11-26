#!/usr/bin/env python3
"""★ 11/20 「終わり」の枝の学習し直し(done_fit3 の続き)。fit3 の枝は摂動の下で誤って立った(全重ね cs60 32 → 28・得 1 失 5、t=13・閉じる 0 回で発火、閉じている最中に発火。LB 0.105 → 0.042)。
   原因の読み: 手本は摂動なしの mini4 だけ → 頭の入力 x が乱れた回は学習の外。枝は x の特徴だけでも立てた。
   直し: 学習のとき x を崩した写しを混ぜる(別のコマの x に入れ替え AUGS・標準化後の x にノイズ AUGN)。正解と自分の指の指令の履歴はそのまま
        → x が当てにならない回は履歴(閉じた回数・最後の閉じるからの step)が門になり、閉じていない・閉じている最中には立たない。
   形は fit3 と同じ: [頭の 1 層目の特徴(凍結・512), 履歴 2] → 64 → 1。動きの出力 7 つは元の頭のまま。
   usage: done_fit4.py <元の頭 head.pt> <出力 head_d.pt> [steps=6000]   env: AUGS(既定 .35)・AUGN(既定 .25)   印 DONEFIT4_DONE"""
import os, sys, zlib, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import done_cv as D
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
K = torch.load(sys.argv[1], weights_only=False, map_location="cpu"); h = int(K["hidden"]); di = int(K["d_in"]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
AUGS = float(os.environ.get("AUGS", .35)); AUGN = float(os.environ.get("AUGN", .25))
l1 = torch.nn.Linear(di, h); l1.load_state_dict({"weight": K["net"]["0.weight"], "bias": K["net"]["0.bias"]})
for p in l1.parameters(): p.requires_grad_(False)
X, L, G, Hh, EP, NM = D.load(); X = np.c_[X, np.zeros((len(X), di - X.shape[1]), np.float32)]
Xn = (torch.tensor(X) - torch.as_tensor(K["mu"]).float()) / torch.as_tensor(K["sd"]).float(); Ht = torch.tensor(Hh); Lt = torch.tensor(L)
feat = lambda xn, hh: torch.cat([torch.nn.functional.gelu(l1(xn)), hh], 1)
def fit(it):
    pos = it[L[it] == 1]; neg = it[L[it] == 0]; net = torch.nn.Sequential(torch.nn.Linear(h + 2, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for s in range(steps):
        b = np.r_[np.random.choice(pos, 256), np.random.choice(neg, 768)]; xb = Xn[b].clone(); u = torch.rand(len(b))
        sh = u < AUGS; xb[sh] = Xn[np.random.choice(it, int(sh.sum()))]                                   # 別のコマの x に入れ替え(履歴・正解は元のまま)
        nz = (u >= AUGS) & (u < AUGS + AUGN); xb[nz] += torch.randn(int(nz.sum()), di) * (0.2 + 0.8 * torch.rand(int(nz.sum()), 1))   # 標準化後の x にノイズ(強さ .2〜1)
        f = feat(xb, Ht[b]); f = torch.cat([torch.nn.functional.dropout(f[:, :h], .2), f[:, h:]], 1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(f)[:, 0], Lt[b]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net
def outs(net, va):   # 素・x を総入れ替え・x に強いノイズ の 3 通りの出力
    with torch.no_grad():
        g = torch.Generator().manual_seed(1); o0 = net(feat(Xn, Ht))[:, 0].numpy(); o1 = net(feat(Xn[torch.randperm(len(Xn), generator=g)], Ht))[:, 0].numpy(); o2 = net(feat(Xn + torch.randn(Xn.shape, generator=g), Ht))[:, 0].numpy()
    return o0, o1, o2
res = [[], [], []]; bad = np.zeros(4)
for fold in range(5):
    va = np.array([zlib.crc32(n.encode()) % 5 == fold for n in NM]); net = fit(np.where(~va & (L >= 0))[0]); O = outs(net, va)
    for k in range(3): res[k].append(D.score(O[k] > 0, L, G, EP, va))
    m = va & (L >= 0); bad += [((O[1] > 0) & m & (Hh[:, 0] == 0)).sum(), (m & (Hh[:, 0] == 0)).sum(), ((O[1] > 0) & m & (Hh[:, 1] == 0)).sum(), (m & (Hh[:, 1] == 0)).sum()]
for k, nm in enumerate(("素", "x 総入れ替え", "x にノイズ 1σ")):
    r = np.array(res[k]); print("学習外 5 分割 [%s]: 区間 %d 早すぎ %d | 終わり %d 中 15 コマ以内に発火 %d | 0 側 %.4f 1 側 %.4f" % (nm, r[:, 0].sum(), r[:, 1].sum(), r[:, 2].sum(), r[:, 3].sum(), r[:, 4].mean(), r[:, 5].mean()), flush=True)
print("x 総入れ替えで立ったコマ: 閉じる 0 回のコマ %d/%d・閉じている最中(最後の閉じるから 0 step)%d/%d" % tuple(bad), flush=True)
net = fit(np.where(L >= 0)[0]); o = outs(net, np.ones(len(L), bool))[0]; print("全部で学習: 0 側 %.4f 1 側 %.4f" % ((o[L == 0] <= 0).mean(), (o[L == 1] > 0).mean()))
K2 = dict(K); K2["dnet"] = net.state_dict(); K2["done"] = "l1+hist2 aug"; torch.save(K2, sys.argv[2]); print("DONEFIT4_DONE", sys.argv[2])

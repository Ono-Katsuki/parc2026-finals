#!/usr/bin/env python3
"""★ 11/20 頭に「終わり」の出力を足す(学習した done の出力で次へ進む)。動きの出力 7 つは変えない(幹は凍結)。
   終わりの枝 = [頭の 1 層目の特徴(凍結), 自分の指の指令の履歴 2] → 64 → 1。履歴 = 閉じるの累計(上限 50)/50・最後の閉じるからの step(上限 40)/40(聞き直しで 0 に戻す)。
   正解は sim の本当の状態から(done_cv.label: 物が置き先から 6cm 以内 かつ 手が 3cm 以上離れた後 = 1。聞き直した時点で残りが無い区間は数えない)。
   usage: done_fit3.py <元の頭 head.pt> <出力 head_d.pt> [steps=4000]   まず課題名の 5 分割で学習外の当たり方を出し、そのあと全部で学習して保存。印 DONEFIT3_DONE"""
import sys, zlib, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import done_cv as D
torch.manual_seed(0); np.random.seed(0)
K = torch.load(sys.argv[1], weights_only=False, map_location="cpu"); h = int(K["hidden"]); di = int(K["d_in"]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
l1 = torch.nn.Linear(di, h); l1.load_state_dict({"weight": K["net"]["0.weight"], "bias": K["net"]["0.bias"]})
X, L, G, Hh, EP, NM = D.load(); X = np.c_[X, np.zeros((len(X), di - X.shape[1]), np.float32)]
with torch.no_grad(): Z = torch.nn.functional.gelu(l1((torch.tensor(X) - torch.as_tensor(K["mu"]).float()) / torch.as_tensor(K["sd"]).float()))
F = torch.cat([Z, torch.tensor(Hh)], 1); Lt = torch.tensor(L)
def fit(it):
    pos = it[L[it] == 1]; neg = it[L[it] == 0]; net = torch.nn.Sequential(torch.nn.Linear(h + 2, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for s in range(steps):
        b = torch.tensor(np.r_[np.random.choice(pos, 256), np.random.choice(neg, 768)]); f = F[b]; f = torch.cat([torch.nn.functional.dropout(f[:, :h], .2), f[:, h:]], 1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(f)[:, 0], Lt[b]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return net, net.eval()(F)[:, 0].numpy()
res = []
for fold in range(5):
    va = np.array([zlib.crc32(n.encode()) % 5 == fold for n in NM]); _, o = fit(np.where(~va & (L >= 0))[0]); res.append(D.score(o > 0, L, G, EP, va))
r = np.array(res); print("学習外 5 分割の合計: 区間 %d 早すぎ %d | 終わり %d 中 15 コマ以内に発火 %d | 0 側 %.4f 1 側 %.4f" % (r[:, 0].sum(), r[:, 1].sum(), r[:, 2].sum(), r[:, 3].sum(), r[:, 4].mean(), r[:, 5].mean()), flush=True)
net, o = fit(np.where(L >= 0)[0]); print("全部で学習: 0 側 %.4f 1 側 %.4f" % ((o[L == 0] <= 0).mean(), (o[L == 1] > 0).mean()))
K2 = dict(K); K2["dnet"] = net.state_dict(); K2["done"] = "l1+hist2"; torch.save(K2, sys.argv[2]); print("DONEFIT3_DONE", sys.argv[2])

#!/usr/bin/env python3
"""★ 11/20 「終わり」の枝を、摂動つきの通しの記録(xl_join.py の done_d/<名前>。聞き直しなし = 1 試行 1 区間)に机上で当てる。
   正解と数え方は done_cv.py と同じ(早すぎ = 終わりの 8 コマより前に立つ・終わりの無い区間で立つ。当たり = 終わりから 15 コマ以内に立つ)。
   立ち上がり(サーバの発火)の回数と、早すぎの内訳(閉じる 0 回・閉じている最中・その他)も出す。
   usage: xl_done.py <名前> <head_d.pt> [<head_d.pt> ...]"""
import sys, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import done_cv as D
X, L, G, Hh, EP, NM = D.load((sys.argv[1],)); print(sys.argv[1], "コマ", len(X), "試行", len(np.unique(EP)), "終わりのある試行", sum(bool((L[EP == e] == 1).any()) for e in np.unique(EP)))
for hp in sys.argv[2:]:
    K = torch.load(hp, weights_only=False, map_location="cpu"); h = int(K["hidden"]); di = int(K["d_in"])
    l1 = torch.nn.Linear(di, h); l1.load_state_dict({"weight": K["net"]["0.weight"], "bias": K["net"]["0.bias"]}); dn = torch.nn.Sequential(torch.nn.Linear(h + 2, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); dn.load_state_dict(K["dnet"])
    with torch.no_grad():
        xn = (torch.tensor(np.c_[X, np.zeros((len(X), di - X.shape[1]), np.float32)]) - torch.as_tensor(K["mu"]).float()) / torch.as_tensor(K["sd"]).float(); o = dn(torch.cat([torch.nn.functional.gelu(l1(xn)), torch.tensor(Hh)], 1))[:, 0].numpy()
    f = o > 0; va = np.ones(len(L), bool); ns, pre, tot, hit, s0, s1 = D.score(f, L, G, EP, va); kinds = [0, 0, 0]; rises = 0; bad = []
    for e in np.unique(EP):
        i = np.where(EP == e)[0]; fr = f[i]; l = L[i]; rises += int((fr[1:] & ~fr[:-1]).sum() + fr[0])
        k = int(np.argmax(l != 0)) - 8 if (l != 0).any() else len(i)
        if fr[:max(0, k)].any():
            t = int(np.argmax(fr[:k])); kinds[0 if Hh[i[t], 0] == 0 else 1 if Hh[i[t], 1] == 0 else 2] += 1; bad.append((NM[i[0]][:60], t, round(float(G[i[t], 0]), 2), round(float(G[i[t], 2]), 2)))
    print("%s: 区間 %d 早すぎ %d(閉じる 0 回 %d・閉じている最中 %d・その他 %d)| 終わり %d 中 15 コマ以内に発火 %d | 0 側 %.4f 1 側 %.4f | 立ち上がり %d 回" % (hp.split("/")[-1], ns, pre, kinds[0], kinds[1], kinds[2], tot, hit, s0, s1, rises))
    for b in bad[:12]: print("   早すぎ:", b[0], "t", b[1], "物−置き先", b[2], "手−物", b[3])

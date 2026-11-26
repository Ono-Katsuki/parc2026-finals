#!/usr/bin/env python3
"""持ちの網の検証(off951・u951 の回): 取りこぼし / 空読み / 持ちの途中で落ちる回数 / 立つ遅れ、とフライパン・ケチャップの終わりの取りこぼし。usage: evdrop.py <ds.npz> <net.pt> [ema th …]"""
import sys, numpy as np, torch
z = np.load(sys.argv[1]); F, Y, H, G, keys = z["F"], z["Y"], z["H"], z["G"], z["keys"]
c = torch.load(sys.argv[2], weights_only=False); n = torch.nn.Sequential(torch.nn.Linear(c["d"], 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); n.load_state_dict(c["net"])
with torch.no_grad(): P = torch.sigmoid(n(torch.tensor((F - c["mu"]) / c["sd"]))[:, 0]).numpy()
a = [float(x) for x in sys.argv[3:]] or [.5, .3]
for i0 in range(0, len(a), 2):
    al, th = a[i0], a[i0 + 1]; m = [0, 0, 0, 0]; pan = 0
    for i, k in enumerate(keys):
        if not ("off951" in k or "u951" in k): continue
        ix = np.where(G == i)[0]; s = 0.0; p = []
        for j in ix: s = al * s + (1 - al) * P[j]; p.append(int(s > th))
        p = np.array(p); y = Y[ix]; m[0] += int(((y == 1) & (p == 0)).sum()); m[1] += int(((y == 0) & (p == 1)).sum()); on = np.where(y == 1)[0]
        if len(on):
            sg = p[on[0]:on[-1] + 1]; m[2] += int(((sg[1:] == 0) & (sg[:-1] == 1)).sum()); f1 = np.where(p[on[0]:] == 1)[0]; m[3] += int(f1[0]) if len(f1) else 99
            if "frying" in k or "ketchup" in k: pan += int(((y[on[0]:on[-1] + 1] == 1) & (sg == 0)).sum())
    print(f"{sys.argv[2].split('/')[-1]} EMA {al} 閾値 {th}: 取りこぼし {m[0]} 空読み {m[1]} 途中で落ちる {m[2]} 立つ遅れ {m[3]} | フライパン・ケチャップの持ちの中の取りこぼし {pan}")

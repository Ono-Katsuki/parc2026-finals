#!/usr/bin/env python3
"""★ 11/20 xl_done.py の続き: 門つきの枝(dgate があれば min)も読み、試行ごとに「最初の立ち上がり」が成功した試行の中かどうかを出す。
   聞き直しなしで成功した試行の途中で立つ = 聞き直すと壊しうる(害の候補)。失敗した試行で立つ = 害は無い(やり直しになる)。
   usage: xl_done2.py <名前> <head_d.pt> [...]"""
import sys, json, glob, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import done_cv as D
F = torch.nn.functional
for hp in sys.argv[2:]:
    K = torch.load(hp, weights_only=False, map_location="cpu"); h = int(K["hidden"]); di = int(K["d_in"]); l1 = torch.nn.Linear(di, h); l1.load_state_dict({"weight": K["net"]["0.weight"], "bias": K["net"]["0.bias"]})
    f = torch.nn.Sequential(torch.nn.Linear(h + 2, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); f.load_state_dict(K["dnet"]); g = None
    if "dgate" in K: g = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.GELU(), torch.nn.Linear(16, 1)); g.load_state_dict(K["dgate"])
    ok_fire = []; ng_fire = 0; n_ok = 0; n = 0
    for p in sorted(glob.glob(f"work/t3lite/done_d/{sys.argv[1]}/*.npz")):
        z = np.load(p); m = json.loads(str(z["meta"])); x = z["x"].astype(np.float32); G = z["g"]; Hh = D.hist(z["y"][:, 6], G[:, 4]); n += 1; suc = m["done"] and not m["collided"]; n_ok += suc
        with torch.no_grad():
            xn = (torch.tensor(np.c_[x, np.zeros((len(x), di - x.shape[1]), np.float32)]) - torch.as_tensor(K["mu"]).float()) / torch.as_tensor(K["sd"]).float(); ht = torch.tensor(Hh); o = f(torch.cat([F.gelu(l1(xn)), ht], 1))[:, 0]
            if g is not None: o = torch.minimum(o, g(ht)[:, 0])
        fr = (o > 0).numpy()
        if fr.any():
            t = int(np.argmax(fr))
            if suc: ok_fire.append((m["task"][:58], m["ep"], "t", int(z["t"][t]), "/", m["steps"], "物−置き先 %.2f 手−物 %.2f 閉じる累計 %d 最後の閉じるから %d" % (G[t, 0], G[t, 2], Hh[t, 0] * 50, Hh[t, 1] * 40)))
            else: ng_fire += 1
    print("%s: 試行 %d(成功 %d)| 成功した試行の途中で立つ %d・失敗した試行で立つ %d" % (hp.split("/")[-1], n, n_ok, len(ok_fire), ng_fire))
    for b in ok_fire[:10]: print("   成功の途中:", *b)

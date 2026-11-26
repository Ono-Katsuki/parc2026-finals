#!/usr/bin/env python3
"""★ 11/06 部屋の種類(カメラの置き方 3 通り)を最初の正面の画面と手先の位置から当てる小さな学習モデル。課題名で選ばないため。
   学習は gt_train(78 課題)+ 色の揺らし、確かめは u40。出力は逆投影のカメラ行列の選択だけに使う(正規化値の選択と同じ扱い。課題は識別しない)。
   usage: room_net.py work/t3lite/room_net.pt"""
import glob, json, re, sys
import numpy as np, torch, torch.nn as nn
CL = ["KITCHEN", "LIVING_ROOM", "STUDY"]
def net(): return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
def load(d):
    X, Y, T = [], [], []
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE", m["task"])
        if c: X.append(np.ascontiguousarray(z["image"])); Y.append(CL.index(c.group(1))); T.append(m["task"])
    return torch.tensor(np.stack(X)).permute(0, 3, 1, 2).float() / 255, torch.tensor(Y), T
dev = "mps" if torch.backends.mps.is_available() else "cpu"
Xt, Yt, Tt = load("work/t3lite/gt_train"); Xv, Yv, Tv = load("work/t3lite/gt_u40"); print("学習", len(Xt), np.bincount(Yt.numpy()), "確かめ", len(Xv), np.bincount(Yv.numpy()), flush=True)
m = net().to(dev); print("パラメータ", sum(p.numel() for p in m.parameters())); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3); Xt = Xt.to(dev); Yt = Yt.to(dev); Xv = Xv.to(dev); Yv = Yv.to(dev)
cw = (1 / torch.bincount(Yt).float()); cw = cw / cw.mean()
for ep in range(60):
    m.train(); p = torch.randperm(len(Xt), device=dev)
    for j in range(0, len(p), 32):
        b = p[j:j + 32]; x = Xt[b]; x = (x * (0.7 + 0.6 * torch.rand(len(x), 3, 1, 1, device=dev)) + 0.15 * (torch.rand(len(x), 3, 1, 1, device=dev) - .5)).clamp(0, 1)
        l = nn.functional.cross_entropy(m(x), Yt[b], weight=cw); opt.zero_grad(); l.backward(); opt.step()
    if (ep + 1) % 10 == 0:
        m.eval()
        with torch.no_grad(): pv = m(Xv).argmax(1); pt = m(Xt).argmax(1)
        print(f"周 {ep+1} 学習 {(pt==Yt).float().mean():.3f} u40 {(pv==Yv).float().mean():.3f}", flush=True)
for i in (pv != Yv).nonzero().flatten().tolist(): print("  外れ", Tv[i][:70], CL[pv[i]])
torch.save({k: v.cpu() for k, v in m.state_dict().items()}, sys.argv[1]); print("ROOM_DONE")

#!/usr/bin/env python3
"""★ 11/13 柄のある物(フライパン)用: t=0 の正面の絵の DINOv2-small 格子(yaw_net と同じ射影)+ 物の位置の見当 → 柄の向き(全周、(cos θ, sin θ))と 中心の直し(見当から本当の中心への水平のずれ)。
   補正器(dref/near)は手本の「指が閉じた所」を答えるので鍋では柄の側へ 5〜10cm 寄る → この型は t=0 の 1 回で中心と向きを決めて固定する。
   usage: fp_net.py --tr a.npz,b.npz --val v1.npz,v2.npz --ref refd/dref6.pt --out yawd/fpn1.pt"""
import argparse, io, math, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, "work/t3lite"); import yaw_net as YN
OSC = 0.05   # 中心の直しの単位[m]
class FPNet(nn.Module):
    def __init__(s, d=32, w=64, p=.2, no=4):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 2, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w + 3, 96), nn.GELU(), nn.Linear(96, no))
    def forward(s, f, g):   # f [B, d, G, G]・g [B, 3](見当、正規化済み)→ [B, 4] = (cos θ, sin θ)(長さ 1)+ 中心の直し xy / OSC
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); h = torch.cat([(x.flatten(2) * a[:, k:k + 1]).sum(-1) for k in range(2)] + [g], 1); y = s.o(h); return torch.cat([y[:, :2] / (y[:, :2].norm(dim=1, keepdim=True) + 1e-6), y[:, 2:]], 1)
HOFF = 0.15   # 中心から柄の掴む点までの距離[m]
def read(y):   # 網の出力 1 行 → (柄の向き[度、全周], 中心の直し xy[m], 柄の掴む点の直し xy[m](no=6 の網だけ、無ければ None))
    return math.degrees(math.atan2(float(y[1]), float(y[0]))), np.asarray(y[2:4], np.float64) * OSC, (np.asarray(y[4:6], np.float64) * OSC if len(y) >= 6 else None)
if __name__ == "__main__":
    from PIL import Image
    ap = argparse.ArgumentParser(); ap.add_argument("--tr"); ap.add_argument("--val"); ap.add_argument("--ref"); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=240); ap.add_argument("--noise", type=float, default=.04); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); enc = YN.Enc(a.ref, dev); dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
    def load(f):
        z = np.load(f, allow_pickle=True); ims = np.stack([dec(b) for b in z["F"]]); F = torch.cat([enc(ims[k:k + 32]).cpu() for k in range(0, len(ims), 32)]); th = np.radians(z["Y"]); return F, z["P"].astype(np.float32), np.stack([np.cos(th), np.sin(th)], 1).astype(np.float32), f.split("/")[-1]
    TR = [load(s) for s in a.tr.split(",")]; VA = [load(s) for s in a.val.split(",")]
    F = torch.cat([t[0] for t in TR]); P = np.concatenate([t[1] for t in TR]); Y = np.concatenate([t[2] for t in TR]); n = len(F); print("学習", n, "枚", F.shape, flush=True)
    m = FPNet(F.shape[1], no=6).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    def batch(Fb, Pb, Yb, s):   # 見当 = 本当の中心 + ずれ(水平 s、高さ s × .3)。答え = 向き + (本当 − 見当) / OSC
        nz = rng.normal(0, 1, Pb.shape).astype(np.float32) * np.array([s, s, s * .3], np.float32); g = torch.as_tensor(((Pb + nz) - YN.GMU) / YN.GSD, device=dev); return Fb.to(dev), g, torch.as_tensor(np.concatenate([Yb, -nz[:, :2] / OSC, (Yb * HOFF - nz[:, :2]) / OSC], 1), device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): f, g, t = batch(v[0], v[1], v[2], s); y = m(f, g).cpu().numpy(); t = t.cpu().numpy()
        m.train(); d = np.arctan2(y[:, 1], y[:, 0]) - np.arctan2(t[:, 1], t[:, 0]); hc = y[:, 2:4] + y[:, :2] * HOFF / OSC; return np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))), np.linalg.norm(y[:, 2:4] - t[:, 2:4], axis=1) * OSC * 100, np.linalg.norm(t[:, 2:4], axis=1) * OSC * 100, np.linalg.norm(hc - t[:, 4:6], axis=1) * OSC * 100, np.linalg.norm(y[:, 4:6] - t[:, 4:6], axis=1) * OSC * 100
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; f, g, t = batch(F[b], P[b], Y[b], a.noise * rng.uniform(.3, 1.5)); y = m(f, g); loss = ((y[:, :2] - t[:, :2]) ** 2).sum(1).mean() + ((y[:, 2:] - t[:, 2:]) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 40 == 39 or ep == a.epochs - 1:
            print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " | ".join("%s[%d] 向き %.1f 度 中心 %.1f→%.1fcm 柄の点: 組み立て %.1fcm(1.5cm 内 %.2f) 直接 %.1fcm(1.5cm 内 %.2f・3cm 内 %.2f)" % (v[3][:-4], len(e), np.median(e), np.median(p0), np.median(p), np.median(hc), (hc < 1.5).mean(), np.median(hd), (hd < 1.5).mean(), (hd < 3).mean()) for v in VA for e, p, p0, hc, hd in [ev(v, a.noise)]), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "osc": OSC, "no": 6}, a.out); print("FP_NET_DONE", flush=True)

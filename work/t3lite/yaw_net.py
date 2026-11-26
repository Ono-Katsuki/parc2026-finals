#!/usr/bin/env python3
"""★ 11/12 本の向きのモデル: t=0 の正面の絵の DINOv2-small パッチ特徴(遠い補正器と同じ射影 32 次元・18×18)+ 物の位置の見当 → (cos 2θ, sin 2θ)。
   θ = 物の yaw + 90 を 180 で畳んだ手先の目標(薄い軸を指で挟む向き)。yaw 0 と 180 は同じ答えになる。
   usage: yaw_net.py --tr a.npz,b.npz[:重み] --val v1.npz,v2.npz --ref refd/dref6.pt --out yawd/yaw1.pt"""
import os, argparse, io, math, sys
import numpy as np, torch, torch.nn as nn
class YawNet(nn.Module):
    def __init__(s, d=32, w=48, p=.2):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 2))
    def forward(s, f, g):   # f [B, d, G, G]・g [B, 3](物の位置の見当、正規化済み)
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); y = s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1)); return y / (y.norm(dim=1, keepdim=True) + 1e-6)
GMU, GSD = np.array([0.0, 0.0, 1.0], np.float32), np.array([0.3, 0.3, 0.2], np.float32)   # 見当の正規化(机の上の範囲)
def theta_of(y):   # 網の出力 → 手先の目標 yaw[度、−90〜90]
    return math.degrees(math.atan2(float(y[1]), float(y[0]))) / 2
class Enc:   # 正面の絵 → 射影済みの格子 [1, d, G, G](推論側の遠い補正器と同じ式)
    def __init__(s, ref, dev):
        from transformers import AutoModel
        H = torch.load(ref, weights_only=False, map_location="cpu"); s.dev = dev; s.d = AutoModel.from_pretrained(os.environ.get("DINO_DIR", "facebook/dinov2-small")).to(dev).eval(); s.P = torch.as_tensor(H["P"], device=dev); s.pmu = torch.as_tensor(H["pmu"], device=dev); s.sc = float(H["sc"]); s.G = int(H["G"])
        s.MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; s.STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
    def __call__(s, ims):   # uint8 [B, H, W, 3]
        x = torch.as_tensor(np.ascontiguousarray(ims), device=s.dev).permute(0, 3, 1, 2).float() / 255; x = (torch.nn.functional.interpolate(x, size=(s.G * 14, s.G * 14), mode="bilinear", align_corners=False) - s.MEAN) / s.STD
        with torch.no_grad(): h = (s.d(pixel_values=x).last_hidden_state[:, 1:] - s.pmu) @ s.P.T
        return h.reshape(len(ims), s.G, s.G, -1).permute(0, 3, 1, 2) / s.sc
if __name__ == "__main__":
    from PIL import Image
    ap = argparse.ArgumentParser(); ap.add_argument("--tr"); ap.add_argument("--val"); ap.add_argument("--ref"); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--noise", type=float, default=.03); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--full", action="store_true"); a = ap.parse_args()   # --full: 11/13 柄のある物(フライパン)用。ラベルは物の yaw そのまま(全周、(cos θ, sin θ))
    dev = "cuda" if torch.cuda.is_available() else "mps"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); enc = Enc(a.ref, dev); dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
    def load(spec):
        f, _, w = spec.partition(":"); z = np.load(f, allow_pickle=True); ims = np.stack([dec(b) for b in z["F"]]); F = torch.cat([enc(ims[k:k + 32]).cpu() for k in range(0, len(ims), 32)]); th = np.radians(z["Y"] if a.full else 2 * (z["Y"] + 90)); return F, z["P"].astype(np.float32), np.stack([np.cos(th), np.sin(th)], 1).astype(np.float32), int(w or 1), z["Y"], f.split("/")[-1]
    TR = [load(s) for s in a.tr.split(",")]; VA = [load(s) for s in a.val.split(",")]
    F = torch.cat([t[0] for t in TR for _ in range(t[3])]); P = np.concatenate([t[1] for t in TR for _ in range(t[3])]); Y = torch.as_tensor(np.concatenate([t[2] for t in TR for _ in range(t[3])])); print("学習", len(F), "枚(重みつき)", F.shape, flush=True)
    m = YawNet(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); n = len(F); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): y = m(v[0].to(dev), g_of(v[1], s)).cpu().numpy()
        m.train(); d = np.arctan2(y[:, 1], y[:, 0]) - np.arctan2(v[2][:, 1], v[2][:, 0]); return np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))) / (1 if a.full else 2)
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; y = m(F[b].to(dev), g_of(P[b], a.noise)); loss = ((y - Y[b].to(dev)) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 40 == 39 or ep == a.epochs - 1:
            print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " | ".join("%s[%d] 中央 %.1f 度 15 度内 %.2f 25 度内 %.2f 最大 %.0f" % (v[5][:-4], len(e), np.median(e), (e < 15).mean(), (e < 25).mean(), e.max()) for v in VA for e in [ev(v, a.noise)]), flush=True)
    for v in VA:   # 見当のずれを大きくしたとき・斜めの本だけ
        e = ev(v, .06); ob = np.abs(((v[4] + 45) % 90) - 45) > 12; print("%s 見当 6cm ずれ: 中央 %.1f 25 度内 %.2f | 斜めの本[%d] 中央 %.1f 25 度内 %.2f" % (v[5][:-4], np.median(e), (e < 25).mean(), int(ob.sum()), np.median(e[ob]) if ob.any() else float("nan"), (e[ob] < 25).mean() if ob.any() else float("nan")), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "full": bool(a.full)}, a.out); print("YAW_NET_DONE", flush=True)

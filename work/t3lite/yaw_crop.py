#!/usr/bin/env python3
"""★ 11/20 向きの網の作り直し(全重ねで本 59 度・モカ 37 度・フライパン 47 度外す → 足して学習し直しても 18/37/20 度止まり)。
   変える点は 2 つ: (1) 画面全体ではなく「物のまわりだけ」を切り出して見る(机の模様・背景に引きずられない)。切り出しの中心は見当(Qwen の点)を画面へ写した所。
   (2) 答えは世界の yaw ではなく「画面の上での向き」。世界の向きへはカメラ行列(サーバは部屋の表 or カメラの網)で戻す → 視点がずれても網の仕事は変わらない。
   画は上下を返して使う(行 = カメラ行列の v。cam_gen7.py の pix_rowcol と同じ並び)。
   usage: yaw_crop.py --tr <元,...> --val <元,...> --cams cams.json --re book --out yawd/yc_book1.pt [--full] [--ctr] [--half 24] [--rot 25]
     元 = 摂動なしの npz(F/P/Y/N。カメラは課題名の部屋で cams.json を引く。名前に部屋が無ければ 元@STUDY)か cam_gen7.py の dir(image/cm/meta。--re で物を選ぶ)。:重み を後ろに付けられる
     --full: 柄のある物(全周)。--ctr: 切り出しの中心から本当の中心への直しも答える(フライパン)"""
import os, sys, argparse, io, glob, json, re, math
import numpy as np, torch, torch.nn as nn
RES = 224; CS = 5.0
class Head(nn.Module):
    def __init__(s, d=384, w=96, p=.2, no=2):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d, w, 1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 2, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w, 96), nn.GELU(), nn.Linear(96, no))
    def forward(s, f):   # f [B, d, 16, 16] → [B, no] = 画面の上の向き (cos kφ, sin kφ)(長さ 1)[+ 中心の直し(切り出しの半幅が 1)]
        x = s.c(f); a = torch.softmax(s.att(x).flatten(2), -1); y = s.o(torch.cat([(x.flatten(2) * a[:, k:k + 1]).sum(-1) for k in range(2)], 1)); return torch.cat([y[:, :2] / (y[:, :2].norm(dim=1, keepdim=True) + 1e-6), y[:, 2:]], 1)
def proj(CM, P):   # 世界の点 [n, 3] → 画素 (u 列, v 行) [n, 2] と、机の面内の動きに対する画素の動き A [n, 2, 2]
    q = np.einsum("nij,nj->ni", CM, np.c_[P, np.ones(len(P))]); u = q[:, 0] / q[:, 2]; v = q[:, 1] / q[:, 2]
    A = np.stack([np.stack([CM[:, 0, 0] - u * CM[:, 2, 0], CM[:, 0, 1] - u * CM[:, 2, 1]], 1), np.stack([CM[:, 1, 0] - v * CM[:, 2, 0], CM[:, 1, 1] - v * CM[:, 2, 1]], 1)], 1) / q[:, 2][:, None, None]
    return np.stack([u, v], 1), A
def back(CM, uv, z):   # 画素 [n, 2] と高さ [n] → 世界の xy [n, 2](サーバの d3 と同じ式)
    u, v = uv[:, 0], uv[:, 1]; A = np.stack([np.stack([CM[:, 0, 0] - u * CM[:, 2, 0], CM[:, 0, 1] - u * CM[:, 2, 1]], 1), np.stack([CM[:, 1, 0] - v * CM[:, 2, 0], CM[:, 1, 1] - v * CM[:, 2, 1]], 1)], 1)
    b = -np.stack([(CM[:, 0, 2] - u * CM[:, 2, 2]) * z + CM[:, 0, 3] - u * CM[:, 2, 3], (CM[:, 1, 2] - v * CM[:, 2, 2]) * z + CM[:, 1, 3] - v * CM[:, 2, 3]], 1); return np.linalg.solve(A, b[:, :, None])[:, :, 0]
class Enc:   # 上下を返した画 [B, 3, H, W](0〜1)と 切り出し(中心の画素・半幅・回し)→ DINOv2-small の格子 [B, 384, 16, 16]
    def __init__(s, dev):
        from transformers import AutoModel
        s.dev = dev; s.d = AutoModel.from_pretrained(os.environ.get("DINO_DIR", "facebook/dinov2-small")).to(dev).eval()
        s.MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; s.STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
    def crop(s, x, c, h, M):   # c [B, 2](u, v)・h [B]・M [B, 2, 2](切り出しの向き → 画面の向き)
        B, _, H, W = x.shape; th = torch.zeros(B, 2, 3, device=s.dev); sc = torch.tensor([2.0 / W, 2.0 / H], device=s.dev)
        th[:, :, :2] = M * h[:, None, None] * sc[None, :, None]; th[:, :, 2] = (c + 0.5) * sc[None] - 1
        return torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(th, (B, 3, RES, RES), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    def feat(s, cr):
        with torch.no_grad(), torch.autocast("cuda", enabled=(s.dev == "cuda")): h = s.d(pixel_values=(cr - s.MEAN) / s.STD).last_hidden_state[:, 1:]
        return h.float().reshape(len(cr), RES // 14, RES // 14, -1).permute(0, 3, 1, 2)
def photo(cr, g):   # 明るさ・色・コントラスト・ぼけ・ざらつき(全重ねの照明・模様・センサーの乱れの代わり)
    B = len(cr); r = lambda lo, hi, sh=(1, 1, 1): torch.rand((B,) + sh, device=cr.device, generator=g) * (hi - lo) + lo
    x = cr * r(.45, 1.4) * r(.85, 1.15, (3, 1, 1)); m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(.6, 1.3) + m
    k = int(torch.randint(1, 6, (1,), generator=g, device=cr.device))
    if k > 1: x = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(x, k), size=(RES, RES), mode="bilinear", align_corners=False)
    gm = x.mean(1, keepdim=True); t = (r(0, 1) < .12).float(); x = x * (1 - t) + gm * t
    return (x + torch.randn(x.shape, device=cr.device, generator=g) * r(0, .07) * (r(0, 1) < .5).float()).clamp(0, 1)
def load(spec, cams, rx):
    from PIL import Image
    spec, _, w = spec.partition(":"); f, _, room = spec.partition("@"); IM, CM, P, Y, N = [], [], [], [], []
    if os.path.isdir(f):
        for p in sorted(glob.glob(f"{f}/*.npz")):
            z = np.load(p, allow_pickle=True); me = json.loads(str(z["meta"])); n = me.get("obj_name") or ""
            if not re.search(rx, n) or me.get("yaw") is None or "obj" not in me["world"]: continue
            rc = me["pix_rowcol"]["obj"]; H = z["image"].shape[0]
            if not (4 <= rc[0] < H - 4 and 4 <= rc[1] < H - 4 and me["pix_depth"]["obj"] > 0): continue   # c7_to_yaw.py と同じ枚だけ(比べるため)
            IM.append(z["image"][::-1]); CM.append(z["cm"]); P.append(me["world"]["obj"]); Y.append(me["yaw"]); N.append(me["task"])
    else:
        z = np.load(f, allow_pickle=True)
        for b, p, y, n in zip(z["F"], z["P"], z["Y"], z["N"]):
            n = str(n); rm = room or next((r for r in ("KITCHEN", "LIVING_ROOM", "STUDY") if r in n), None)
            if rm is None: raise SystemExit(f"部屋が決まらない {f} {n}")
            IM.append(np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))[::-1]); CM.append(cams[rm]); P.append(p); Y.append(y); N.append(n)
    return dict(IM=np.stack(IM).copy(), CM=np.asarray(CM, np.float64), P=np.asarray(P, np.float64), Y=np.asarray(Y, np.float64), N=N, w=int(w or 1), name=os.path.basename(f.rstrip("/")).replace(".npz", ""))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tr"); ap.add_argument("--val"); ap.add_argument("--cams"); ap.add_argument("--re", default="."); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--noise", type=float, default=.03)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--full", action="store_true"); ap.add_argument("--ctr", action="store_true"); ap.add_argument("--half", type=float, default=24.0); ap.add_argument("--rot", type=float, default=25.0); ap.add_argument("--noaug", action="store_true"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); g = torch.Generator(device=dev); g.manual_seed(a.seed)
    cams = {k: np.array(v) for k, v in json.load(open(a.cams)).items()}; enc = Enc(dev); K = 1 if a.full else 2
    TR = [load(s, cams, a.re) for s in a.tr.split(",")]; VA = [load(s, cams, a.re) for s in a.val.split(",")]
    cat = lambda k: np.concatenate([t[k] for t in TR for _ in range(t["w"])]); IM = torch.as_tensor(cat("IM")); CM = cat("CM"); P = cat("P"); Y = cat("Y"); n = len(P)
    print("学習", n, "枚(重みつき)", {t["name"]: len(t["P"]) for t in TR}, "| 半幅", a.half, "px・回し ±", a.rot, "度", flush=True)
    def batch(IMs, CMs, Ps, Ys, s, train, r=rng):   # → 格子・ラベル [B, 2 or 4]・戻すための (中心, 半幅, M, A, z)
        B = len(Ps); Pn = Ps + r.normal(0, 1, Ps.shape) * np.array([s, s, s * .6]); c, _ = proj(CMs, Pn); ct, A = proj(CMs, Ps)
        be = np.radians(r.uniform(-a.rot, a.rot, B)) if train else np.zeros(B); h = a.half * (r.uniform(.85, 1.2, B) if train else np.ones(B))
        M = np.stack([np.stack([np.cos(be), -np.sin(be)], 1), np.stack([np.sin(be), np.cos(be)], 1)], 1); Mi = np.transpose(M, (0, 2, 1))
        d = np.einsum("nij,nj->ni", Mi, np.einsum("nij,nj->ni", A, np.stack([np.cos(np.radians(Ys)), np.sin(np.radians(Ys))], 1))); ph = np.arctan2(d[:, 1], d[:, 0]) * K
        lab = np.stack([np.cos(ph), np.sin(ph)], 1)
        if a.ctr: lab = np.c_[lab, np.einsum("nij,nj->ni", Mi, ct - c) / h[:, None] * CS]   # 中心の直しは半幅の 1/CS を 1 に(そのままだと向きの損失に埋もれて 0 を答える網になった)
        x = IMs.to(dev).permute(0, 3, 1, 2).float() / 255; cr = enc.crop(x, torch.as_tensor(c, device=dev, dtype=torch.float32), torch.as_tensor(h, device=dev, dtype=torch.float32), torch.as_tensor(M, device=dev, dtype=torch.float32))
        if train and not a.noaug: cr = photo(cr, g)
        return enc.feat(cr), torch.as_tensor(lab, device=dev, dtype=torch.float32), (c, h, M, A, Pn[:, 2])
    def read(y, CMs, aux):   # 網の答え → 世界の yaw[度] と(--ctr なら)中心の xy
        c, h, M, A, z = aux; ph = np.arctan2(y[:, 1], y[:, 0]) / K; d = np.einsum("nij,nj->ni", M, np.stack([np.cos(ph), np.sin(ph)], 1)); wd = np.linalg.solve(A, d[:, :, None])[:, :, 0]
        return np.degrees(np.arctan2(wd[:, 1], wd[:, 0])), (back(CMs, c + np.einsum("nij,nj->ni", M, y[:, 2:4]) * h[:, None] / CS, z) if a.ctr else None)
    m = Head(no=4 if a.ctr else 2).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    def ev(v, s):
        m.eval(); r = np.random.default_rng(1); E, C = [], []
        for k in range(0, len(v["P"]), 128):
            sl = slice(k, k + 128); f, _, aux = batch(torch.as_tensor(v["IM"][sl]), v["CM"][sl], v["P"][sl], v["Y"][sl], s, False, r)
            with torch.no_grad(): y = m(f).cpu().numpy()
            yw, cx = read(y, v["CM"][sl], aux); dd = np.radians(yw - v["Y"][sl]) * K; E.append(np.degrees(np.abs(np.arctan2(np.sin(dd), np.cos(dd)))) / K)
            if a.ctr: C.append(np.linalg.norm(cx - v["P"][sl][:, :2], axis=1) * 100)
        m.train(); return np.concatenate(E), (np.concatenate(C) if a.ctr else None)
    def line(s):
        o = []
        for v in VA:
            e, c = ev(v, s); o.append("%s[%d] 中央 %.1f 度 25 度内 %.2f" % (v["name"], len(e), np.median(e), (e < 25).mean()) + (" 中心 %.1fcm" % np.median(c) if a.ctr else ""))
        return " | ".join(o)
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; f, lab, _ = batch(IM[b], CM[b], P[b], Y[b], a.noise, True); y = m(f); loss = ((y - lab) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 10 == 9 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + line(a.noise), flush=True)
    for s in (0.0, .06): print(f"見当 {s * 100:.0f}cm ずれ: " + line(s), flush=True)
    for v in VA:   # 課題ごと(どの課題で外すか)
        e, _ = ev(v, a.noise); T = {}
        for t, x in zip(v["N"], e): T.setdefault(t[:60], []).append(x)
        print(v["name"], "25 度超", int((e >= 25).sum()), "/", len(e), {t: f"{int((np.array(x) >= 25).sum())}/{len(x)}" for t, x in sorted(T.items())}, flush=True)
    torch.save({"net": m.state_dict(), "full": bool(a.full), "ctr": bool(a.ctr), "half": a.half, "res": RES, "cs": CS}, a.out); print("YAW_CROP_DONE", flush=True)

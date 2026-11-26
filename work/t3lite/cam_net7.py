#!/usr/bin/env python3
"""★ 11/20 cam_net7: 全重ね(視点 × ぼけ × 見た目)の画 c7_all・c7y_tr(cam_gen7.py・Pod の EGL・視点の本当の値つき)を足す。きっかけ: u40h 全重ねの通しで最初の点の大外しのうち視点の網の分が 11/80 本、c7_ho で外し 7%。
   これまでの学習の画は「視点だけ」+ 後から掛けたノイズで、机・背景の差し替えと重なった画は無かった。物差しは cam_dir.py c7_ho(学習外の init)。Pod(cuda)でも Mac でも動く。C7=置き場,置き場 で足す。
   ★ 11/17 視点の網の学習し直し。根拠: cam.pt(cam_net2)は素の画でも別の init だと既定の視点を返さない(gt_cover 68/648・gt_pool 110/981・通しの u40 で 8/40 前後)→ 網ありで u40 27 → 13。
   学習の画が課題ごとに init 0/1 の 2 場面だけだった(cam_gen は sc.reset(vi))。init の違う画を足す: gt_view/gt_view2(視点の値つき)と gt_cover/gt_pool/gt_t3d/gt_train(素 = 既定)。確かめは課題で分ける。
   usage: cam_net7.py <出力 .pt> [周=30]   印 CAMNET7_DONE"""
import glob, json, re, sys, numpy as np, torch, torch.nn as nn, multiprocessing as _mp
try: _mp.set_start_method('fork')
except RuntimeError: pass
sys.path.insert(0, "work/t3lite"); from cam_net import Net, enc, dec, CL
ST = "work/t3lite/"; old = torch.load(ST + "cam_net3.pt", weights_only=False, map_location="cpu"); EP = int(sys.argv[2]) if len(sys.argv) > 2 else 30
X, Y, R, T, S = [], [], [], [], []
def add(im, v, task, src):
    c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE", task)
    if c is None or im.shape != (128, 128, 3) or im.mean() < 5: return   # ★ 11/18 cam_net6: Mac の描画の不具合で真っ黒な画は捨てる
    X.append(im); Y.append(enc(np.asarray(v, np.float32))); R.append(CL.index(c.group(1))); T.append(task); S.append(src)
for d in ("camd", "camd2", "camd3", "camd4"):   # ★ cam_net6: camd4 = 当て布(macfix)ありで撮り直した照明の変種(別の種)   # ★ 11/18 cam_net5: camd3 = 照明の変種を部屋ごとに全部なめた画(全重ねの部屋違い 7/30 は居間の未見の照明)
    for f in sorted(glob.glob(ST + d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        for im, v in zip(z["image"], z["view"]): add(np.asarray(im, np.uint8), v, m["task"], d)
for d in ("gt_view", "gt_view2", "gt_cover", "gt_pool", "gt_t3d", "gt_train"):
    for f in sorted(glob.glob(ST + d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); add(np.asarray(z["image"], np.uint8), m.get("view", [0, 0, 100, 0, 0]), m["task"], d)
import os
for d in [x for x in os.environ.get("C7", "").split(",") if x]:   # ★ cam_net7: 全重ねの画
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); add(np.asarray(z["image"], np.uint8), m.get("view", [0, 0, 100, 0, 0]), m["task"], "c7")
NC7 = sum(1 for s_ in S if s_ == "c7")
# ★ 11/17 夜 cam_net4: LIBERO-plus のノイズ 5 種(動き・ぼかし・ズーム・霧・ガラス × 強さ 1〜10)を掛けた写しを足す。根拠: 全重ねで網の大外し 21/60、ズームぼかし(n21〜30)で 10/13
def _cor(a):
    i, im, n = a
    import numpy as np; from PIL import Image; from libero.libero.envs import env_wrapper as W
    np.random.seed(i); p = Image.fromarray(im); t = (n - 1) // 10; sv = n - 10 * t
    try: o = [W.motion_blur, W.gaussian_blur, W.zoom_blur, W.fog, W.glass_blur][t](p, severity=sv)
    except Exception: return None
    o = np.asarray(o); return np.clip(o, 0, 255).astype(np.uint8)[..., :3] if o.shape[:2] == (128, 128) else None
if __name__ == "__main__":
    import multiprocessing as mp, random as _r
    rr_ = _r.Random(4); n0 = len(X); idx = [i for i in range(0, n0, 3) if S[i] != "c7"]; nz = [rr_.choice([rr_.randint(1, 50), rr_.randint(21, 30)]) for _ in idx]   # ズームを厚めに   # c7 = 全重ねの画にはもうノイズが乗っている
    with mp.Pool(int(os.environ.get("NP", 6))) as pool: out = pool.map(_cor, [(i, X[i], n) for i, n in zip(idx, nz)], chunksize=64)
    NZ = [0] * n0
    for i, n, o in zip(idx, nz, out):
        if o is not None and o.shape == (128, 128, 3): X.append(o); Y.append(Y[i]); R.append(R[i]); T.append(T[i]); S.append("nz%d" % ((n - 1) // 10)); NZ.append(n)
    print("ノイズの写し", len(X) - n0, flush=True)
X = np.stack(X); Y = np.stack(Y); R = np.array(R); S = np.array(S); tasks = sorted(set(T)); va = set(tasks[::7]); iv = np.array([t in va for t in T]); pl = np.abs(Y).sum(1) == 0
print("枚数", len(X), "確かめ", int(iv.sum()), "素", int(pl.sum()), "課題", len(tasks), {s: int((S == s).sum()) for s in sorted(set(S))}, flush=True)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; m = Net().to(dev); m.load_state_dict({k: v.float() for k, v in old["sd"].items()})
Xt = torch.tensor(X[~iv]).permute(0, 3, 1, 2).contiguous(); Yt = torch.tensor(Y[~iv]); Rt = torch.tensor(R[~iv])
opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(Xt) // 64 + 1))
def rnd(v): return np.c_[np.round(v[:, 0]), np.where(v[:, 1] > 7.5, 15, 0), np.round(v[:, 2]), 2 * np.round(v[:, 3] / 2), 2 * np.round(v[:, 4] / 2)]
def ev():
    m.eval(); o = []; rr = []; Xv = X[iv]
    with torch.no_grad():
        for j in range(0, len(Xv), 256): a, b = m(torch.tensor(Xv[j:j + 256]).permute(0, 3, 1, 2).float().div(255).to(dev)); rr.append(a.argmax(1).cpu().numpy()); o.append(b.cpu().numpy())
    pv = dec(np.concatenate(o)); tv = dec(Y[iv]); rr = np.concatenate(rr); ex = (rnd(pv) == rnd(tv)).all(1); p_ = pl[iv]; s_ = S[iv]
    return (rr == R[iv]).mean(), np.abs(pv - tv)[~p_].mean(0), {s: f"{int(ex[p_ & (s_ == s)].sum())}/{int((p_ & (s_ == s)).sum())}" for s in sorted(set(s_)) if (p_ & (s_ == s)).any()}, float(ex[~p_].mean())
for ep in range(EP):
    m.train(); p = torch.randperm(len(Xt)); tl = 0
    for j in range(0, len(p), 64):
        b = p[j:j + 64]; x = Xt[b].float().div(255).to(dev); x = (x * (0.6 + 0.8 * torch.rand(len(x), 3, 1, 1, device=dev)) + 0.2 * (torch.rand(len(x), 3, 1, 1, device=dev) - .5) + 0.08 * torch.rand(len(x), 1, 1, 1, device=dev) * torch.randn_like(x)).clamp(0, 1)
        a, y = m(x); l = nn.functional.cross_entropy(a, Rt[b].to(dev)) + 10 * nn.functional.smooth_l1_loss(y, Yt[b].to(dev), beta=.02); opt.zero_grad(); l.backward(); opt.step(); sch.step(); tl += float(l)
    if ep == 0 or (ep + 1) % 5 == 0 or ep == EP - 1:
        ra, er, px, vx = ev(); print(f"周 {ep+1} loss {tl/(len(p)//64+1):.4f} 部屋 {ra:.3f} 視点ありの値の誤差 {np.round(er, 2).tolist()} 視点ありで丸めて一致 {vx:.2f} 素で既定と一致 {px}", flush=True)
torch.save({"sd": {k: v.cpu() for k, v in m.state_dict().items()}, "fovy": old["fovy"], "def": old["def"]}, sys.argv[1]); print("CAMNET7_DONE")

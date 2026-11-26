#!/usr/bin/env python3
"""★ 11/17 視点の網の学習し直し。根拠: cam.pt(cam_net2)は素の画でも別の init だと既定の視点を返さない(gt_cover 68/648・gt_pool 110/981・通しの u40 で 8/40 前後)→ 網ありで u40 27 → 13。
   学習の画が課題ごとに init 0/1 の 2 場面だけだった(cam_gen は sc.reset(vi))。init の違う画を足す: gt_view/gt_view2(視点の値つき)と gt_cover/gt_pool/gt_t3d/gt_train(素 = 既定)。確かめは課題で分ける。
   usage: cam_net3.py <出力 .pt> [周=30]   印 CAMNET3_DONE"""
import glob, json, re, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "work/t3lite"); from cam_net import Net, enc, dec, CL
ST = "work/t3lite/"; old = torch.load(ST + "cam_net2.pt", weights_only=False, map_location="cpu"); EP = int(sys.argv[2]) if len(sys.argv) > 2 else 30
X, Y, R, T, S = [], [], [], [], []
def add(im, v, task, src):
    c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE", task)
    if c is None or im.shape != (128, 128, 3): return
    X.append(im); Y.append(enc(np.asarray(v, np.float32))); R.append(CL.index(c.group(1))); T.append(task); S.append(src)
for d in ("camd", "camd2"):
    for f in sorted(glob.glob(ST + d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        for im, v in zip(z["image"], z["view"]): add(np.asarray(im, np.uint8), v, m["task"], d)
for d in ("gt_view", "gt_view2", "gt_cover", "gt_pool", "gt_t3d", "gt_train"):
    for f in sorted(glob.glob(ST + d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); add(np.asarray(z["image"], np.uint8), m.get("view", [0, 0, 100, 0, 0]), m["task"], d)
X = np.stack(X); Y = np.stack(Y); R = np.array(R); S = np.array(S); tasks = sorted(set(T)); va = set(tasks[::7]); iv = np.array([t in va for t in T]); pl = np.abs(Y).sum(1) == 0
print("枚数", len(X), "確かめ", int(iv.sum()), "素", int(pl.sum()), "課題", len(tasks), {s: int((S == s).sum()) for s in sorted(set(S))}, flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = Net().to(dev); m.load_state_dict({k: v.float() for k, v in old["sd"].items()})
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
torch.save({"sd": {k: v.cpu() for k, v in m.state_dict().items()}, "fovy": old["fovy"], "def": old["def"]}, sys.argv[1]); print("CAMNET3_DONE")

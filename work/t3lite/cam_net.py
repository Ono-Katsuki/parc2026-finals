#!/usr/bin/env python3
"""★ 11/16 視点を当てる小さなモデル: 最初の正面の画 → 部屋の種類(3)と視点の 5 つの値(水平・垂直・倍率・端の回転 2 つ)。
   逆投影のカメラ行列をこの値から組み立てる(固定の行列は視点の摂動で 60/60 → 8/60 に落ちた)。課題は識別しない。
   usage: cam_net.py <データの置き場> <出力 .pt> [周=40]   印 CAMNET_DONE"""
import glob, json, re, sys, numpy as np, torch, torch.nn as nn
CL = ["KITCHEN", "LIVING_ROOM", "STUDY"]; SC = np.array([75., 15., 100., 10., 10.], np.float32)
def enc(v):   # 値 → 学習の的(角度は ±180 に直す)
    v = np.asarray(v, np.float32).copy(); 
    for i in (0, 3, 4): v[..., i] = (v[..., i] + 180) % 360 - 180
    v[..., 2] -= 100; return v / SC
def dec(y): v = np.asarray(y, np.float32) * SC; v[..., 2] += 100; return v
def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
class Net(nn.Module):
    def __init__(s, w=48):
        super().__init__(); s.f = nn.Sequential(blk(3, w), blk(w, w * 2), blk(w * 2, w * 4), blk(w * 4, w * 4), blk(w * 4, w * 4)); s.h = nn.Sequential(nn.Flatten(), nn.Linear(w * 4 * 16, 256), nn.GELU(), nn.Linear(256, 8))
    def forward(s, x): y = s.h(s.f(x)); return y[:, :3].contiguous(), y[:, 3:].contiguous()
def quat2mat(q):   # wxyz
    w, x, y, z = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def cmat(p, q, fovy, H=128, W=128):   # robosuite get_camera_transform_matrix と同じ(sim なし)
    f = 0.5 * H / np.tan(np.radians(fovy) / 2); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]]); R = np.eye(4); R[:3, :3] = quat2mat(q) @ np.diag([1., -1., -1.]); R[:3, 3] = p
    K4 = np.eye(4); K4[:3, :3] = K; return (K4 @ np.linalg.inv(R))
def back(CM, u, v, z):
    A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z+CM[1,3]-v*CM[2,3]]); return np.linalg.solve(A, b)
if __name__ == "__main__":
    sys.path.insert(0, "work/t3lite"); import cam_gen as G
    X, Y, R, T, CMs, P0, POS = [], [], [], [], [], [], []
    for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); c = re.search(r"(KITCHEN|LIVING_ROOM|STUDY)_SCENE", m["task"]); n = len(z["image"])
        if not c: continue
        X.append(z["image"]); Y.append(enc(z["view"])); R += [CL.index(c.group(1))] * n; T += [m["task"]] * n; CMs.append(z["cm"]); P0 += [(m["p0"], m["q0"])] * n; POS += [[p for k, p in m["pos"].items() if 0.3 < p[2] < 1.3][:12]] * n
    X = np.concatenate(X); Y = np.concatenate(Y); R = np.array(R); CMs = np.concatenate(CMs); tasks = sorted(set(T)); va = set(tasks[::7]); iv = np.array([t in va for t in T]); print("枚数", len(X), "確かめ", int(iv.sum()), "部屋", np.bincount(R), flush=True)
    DEF = {}   # 部屋ごとの素のカメラ(位置・向き)。fovy は保存した行列から逆算
    for r in range(3): i = int(np.where(R == r)[0][0]); DEF[r] = P0[i]
    i0 = int(np.where((np.abs(Y).sum(1) == 0))[0][0]); fov = min(np.arange(30, 91, .5), key=lambda a: np.abs(cmat(*P0[i0], a)[:3] - CMs[i0][:3]).max()); print("fovy", fov, "行列の差", float(np.abs(cmat(*P0[i0], fov)[:3] - CMs[i0][:3]).max()), flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = Net().to(dev); print("パラメータ", sum(p.numel() for p in m.parameters()))
    Xt = torch.tensor(X[~iv]).permute(0, 3, 1, 2).contiguous(); Yt = torch.tensor(Y[~iv]); Rt = torch.tensor(R[~iv]); EP = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * (len(Xt) // 64 + 1))
    def ev():
        m.eval(); o = []; rr = []
        with torch.no_grad():
            for j in range(0, int(iv.sum()), 256): a, b = m(torch.tensor(X[iv][j:j + 256]).permute(0, 3, 1, 2).float().div(255).to(dev)); rr.append(a.argmax(1).cpu().numpy()); o.append(b.cpu().numpy())
        pv = dec(np.concatenate(o)); rr = np.concatenate(rr); tv = dec(Y[iv]); ix = np.where(iv)[0]; E = []
        for n_, i in enumerate(ix):   # 物の本当の位置を本当の行列で画素へ → 当てた行列で戻したときの水平のずれ
            v = pv[n_]; v5 = (round(float(v[0])), 15 if v[1] > 7.5 else 0, round(float(v[2])), 2 * round(float(v[3]) / 2), 2 * round(float(v[4]) / 2)); p, q = G.pose(*DEF[int(rr[n_])], *v5); C = cmat(p, q, fov)
            for P in POS[i][:6]:
                h = CMs[i] @ np.r_[P, 1.]; 
                if h[2] <= 0: continue
                try: E.append(float(np.linalg.norm(back(C, h[0] / h[2], h[1] / h[2], P[2]) - np.array(P[:2]))))
                except Exception: E.append(1.0)
        E = np.array(E); return (rr == R[iv]).mean(), np.abs(pv - tv).mean(0), E
    for ep in range(EP):
        m.train(); p = torch.randperm(len(Xt)); tl = 0
        for j in range(0, len(p), 64):
            b = p[j:j + 64]; x = Xt[b].float().div(255).to(dev); x = (x * (0.6 + 0.8 * torch.rand(len(x), 3, 1, 1, device=dev)) + 0.2 * (torch.rand(len(x), 3, 1, 1, device=dev) - .5) + 0.08 * torch.rand(len(x), 1, 1, 1, device=dev) * torch.randn_like(x)).clamp(0, 1)
            a, y = m(x); l = nn.functional.cross_entropy(a, Rt[b].to(dev)) + 10 * nn.functional.smooth_l1_loss(y, Yt[b].to(dev), beta=.02); opt.zero_grad(); l.backward(); opt.step(); sch.step(); tl += float(l)
        if (ep + 1) % 5 == 0 or ep == EP - 1:
            ra, er, E = ev(); print(f"周 {ep+1} loss {tl/(len(p)//64+1):.4f} 部屋 {ra:.3f} 値の誤差(水平° 垂直° 倍率% 端°×2) {np.round(er, 2).tolist()} 逆投影のずれ 中央 {np.median(E)*100:.1f}cm 90% {np.quantile(E, .9)*100:.1f}cm 3cm以内 {(E < .03).mean():.2f}", flush=True)
    torch.save({"sd": {k: v.cpu() for k, v in m.state_dict().items()}, "fovy": float(fov), "def": {CL[r]: DEF[r] for r in DEF}}, sys.argv[2]); print("CAMNET_DONE")

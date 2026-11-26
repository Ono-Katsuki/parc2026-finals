#!/usr/bin/env python3
"""★ 11/18 種類の網の 2 版(ユーザーの指示)。kind_net.py に 掴む点のまわり 48px の切り出し(DINO 格子)の枝を足す。
   全体の格子だけだと物が数マスで、黒い椀・プリン・フライパンを外していた(kind3: 摂動つき 177 枚で 縁 5・柄 2)。
   切り出しの中心: 学習は pix_rowcol.obj(配列の添字は 行 127−r・列 c)に ±jit 画素の揺らし、推論は Qwen の掴む画素。
   usage: kind_net2.py --ref work/t3sub_k/model_weights/yaw.pt --per 3000 --epochs 120 --seed 0 --out work/t3lite/kindd/kind4_s0.pt   印 KIND_NET_DONE"""
import argparse, glob, json, sys, os, collections
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_net import Enc, GMU, GSD
from kind_net import label
C = 24
def crop(im, r, c):   # im uint8 [H, W, 3]・(r, c) は配列の添字。はみ出しは黒
    p = np.pad(im, ((C, C), (C, C), (0, 0))); r, c = int(np.clip(round(r), 0, im.shape[0] - 1)) + C, int(np.clip(round(c), 0, im.shape[1] - 1)) + C; return p[r - C:r + C, c - C:c + C]
class KindNet2(nn.Module):
    def __init__(s, d=32, w=48, p=.2):
        super().__init__(); mk = lambda: nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.c, s.c2 = mk(), mk(); s.att, s.att2 = nn.Conv2d(w, 1, 1), nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w + 3, 96), nn.GELU(), nn.Linear(96, 7))
    def forward(s, f, f2, g):
        def br(c, at, f):
            x = c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(at(x).flatten(2), -1); return (x.flatten(2) * a).sum(-1)
        return s.o(torch.cat([br(s.c, s.att, f), br(s.c2, s.att2, f2), g], 1))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=3000); ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--noise", type=float, default=.03); ap.add_argument("--jit", type=float, default=4.0); ap.add_argument("--nj", type=int, default=3); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ref", default="work/t3sub_k/model_weights/yaw.pt"); a = ap.parse_args()
    dev = "mps"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); drng = np.random.default_rng(0); enc = Enc(a.ref, dev)
    E = lambda I: torch.cat([enc(I[k:k + 32]).cpu().half() for k in range(0, len(I), 32)])
    def load(dirs, per, nj, jit):
        I, X, P, Y, N = [], [], [], [], []
        for d in dirs:
            fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); fs = [fs[i] for i in drng.permutation(len(fs))[:per]]
            for f in fs:
                try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); p = m["world"]["obj"]; n = m["obj_name"]; rc = m["pix_rowcol"]["obj"]; im = np.asarray(z["image"], np.uint8)
                except Exception: continue
                if not n or p is None or rc is None or im.shape != (128, 128, 3): continue
                I.append(im); P.append(p); Y.append(label(n)); N.append(n.lower()); X.append(np.stack([crop(im, 127 - rc[0] + drng.normal(0, jit), rc[1] + drng.normal(0, jit)) for _ in range(nj)]))
        I = np.stack(I); X = np.stack(X); return E(I), torch.stack([E(X[:, j]) for j in range(X.shape[1])], 1), np.asarray(P, np.float32), torch.as_tensor(np.asarray(Y, np.float32)), N
    TR = load(["gt_view", "gt_view2", "gt_pool", "gt_cover", "gt_t3d", "gt_train", "gt_cad", "gt_off", "gt_view_nz"], a.per, a.nj, a.jit); VA = {d: load([d], 400, 1, 3.0) for d in ["gt_u40", "gt_view_ho"]}
    F, F2, P, Y, _ = TR; n = len(F); print("学習", n, "枚", flush=True)
    pw = torch.as_tensor([(n - float(Y[:, k].sum())) / max(1.0, float(Y[:, k].sum())) for k in (1, 2, 3, 4)], device=dev).clamp(max=20)
    m = KindNet2(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): y = torch.cat([m(v[0][k:k + 256].float().to(dev), v[1][k:k + 256, 0].float().to(dev), g_of(v[2][k:k + 256], s)).cpu() for k in range(0, len(v[0]), 256)])
        m.train(); t = v[3]; dz = ((y[:, 0] - t[:, 0]).abs() * 10); cls = ((y[:, 1:5] > 0).float() == t[:, 1:5]); rr = ((y[:, 5:] - t[:, 5:]).abs() * torch.tensor([5.0, 10.0]))[t[:, 4] > 0]
        bad = [v[4][i] for i in range(len(t)) if dz[i] > 2 or not bool(cls[i].all())]
        return "高さ 2cm 超え %d/%d | 本 %d モカ %d 柄 %d 縁 %d の誤り | 縁の高さ 1cm 超え %d/%d" % (int((dz > 2).sum()), len(t), *[int((~cls[:, k]).sum()) for k in range(4)], int((rr[:, 1] > 1).sum()), len(rr)), bad
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; j = torch.as_tensor(rng.integers(0, F2.shape[1], len(b))); y = m(F[b].float().to(dev), F2[torch.as_tensor(b), j].float().to(dev), g_of(P[b], a.noise)); t = Y[b].to(dev)
            loss = nn.functional.smooth_l1_loss(y[:, 0], t[:, 0], beta=.1) * 4 + nn.functional.binary_cross_entropy_with_logits(y[:, 1:5], t[:, 1:5], pos_weight=pw) + (nn.functional.smooth_l1_loss(y[:, 5], t[:, 5], beta=.1) + nn.functional.smooth_l1_loss(y[:, 6], t[:, 6], beta=.1)) * 2; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 20 == 19 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " || ".join(d + ": " + ev(v, a.noise)[0] for d, v in VA.items()), flush=True)
    for d, v in VA.items():
        for s in (.03, .06): r, bad = ev(v, s); print(d, "見当のずれ %dcm:" % (s * 100), r, dict(collections.Counter(bad).most_common(8)), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "crop": C}, a.out); print("KIND_NET_DONE", flush=True)

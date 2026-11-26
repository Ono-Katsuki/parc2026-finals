#!/usr/bin/env python3
"""★ 11/18 物の名前の分岐(本・プリン・瓶の掴む高さ、本/モカの向きの網、フライパンの型)を学習した網に置き換える。
   入力は向きの網と同じ(t=0 の正面の絵の DINO 格子 + 掴む点の見当)。出力 = [掴む高さのずれ/0.1, 本の向きを使う, モカの向きを使う, 柄を掴む型] (後ろ 3 つはロジット)。
   ラベルは sim の本当の物の名前から(Qwen の答えは使わない)。検証は学習外の課題(gt_u40・gt_view_ho)。
   usage: kind_net.py --out kindd/kind1.pt [--per 1200]"""
import argparse, glob, json, sys, os
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_net import Enc, GMU, GSD
class KindNet(nn.Module):
    def __init__(s, d=32, w=48, p=.2):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 7))
    def forward(s, f, g):
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
def label(n):   # 本当の物の名前 → [dz/0.1, 本, モカ, フライパン](policy_server の分岐と同じ値)
    n = n.lower().replace("_", " "); rv = ((0.040, 0.035) if "white" in n else (0.053, 0.052)) if "bowl" in n else (0.053, 0.052) if "plate" in n else ((0.044, 0.139) if "red" in n else (0.049, 0.103) if "yellow" in n else (0.047, 0.110)) if "mug" in n else None   # 縁の半径・上端の高さ(mini_dagger.py rvis_of と同じ)
    return [0.85 if "book" in n else -0.2 if "pudding" in n else 0.7 if "salad" in n else 0.0, float("book" in n), float("moka" in n), float("fry" in n), float(rv is not None), rv[0] / 0.05 if rv else 0.0, rv[1] / 0.1 if rv else 0.0]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=1200); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--noise", type=float, default=.03); ap.add_argument("--ref", default="work/t3lite/refd/dref6.pt"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps"; torch.manual_seed(0); rng = np.random.default_rng(0); enc = Enc(a.ref, dev)
    def load(dirs, per):
        I, P, Y, N = [], [], [], []
        for d in dirs:
            fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); fs = [fs[i] for i in rng.permutation(len(fs))[:per]]
            for f in fs:
                try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); p = m["world"]["obj"]; n = m["obj_name"]
                except Exception: continue
                if not n or p is None: continue
                I.append(z["image"]); P.append(p); Y.append(label(n)); N.append(n.lower())
        I = np.stack(I); F = torch.cat([enc(I[k:k + 32]).cpu().half() for k in range(0, len(I), 32)]); return F, np.asarray(P, np.float32), torch.as_tensor(np.asarray(Y, np.float32)), N
    TR = load(["gt_view", "gt_view2", "gt_pool", "gt_cover", "gt_t3d", "gt_train", "gt_cad", "gt_off", "gt_view_nz"] + [d for d in os.environ.get("KN_EXTRA", "").split(",") if d], a.per); VA = {d: load([d], 400) for d in ["gt_u40", "gt_view_ho"] + (["c7_ho"] if os.path.isdir("work/t3lite/c7_ho") else [])}
    F, P, Y, _ = TR; n = len(F); print("学習", n, "枚 | 本 %d プリン/瓶 %d モカ %d フライパン %d" % (int(Y[:, 1].sum()), int(((Y[:, 0] != 0) & (Y[:, 1] == 0)).sum()), int(Y[:, 2].sum()), int(Y[:, 3].sum())), flush=True)
    pw = torch.as_tensor([(n - float(Y[:, k].sum())) / max(1.0, float(Y[:, k].sum())) for k in (1, 2, 3, 4)], device=dev).clamp(max=20)
    m = KindNet(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): y = torch.cat([m(v[0][k:k + 256].float().to(dev), g_of(v[1][k:k + 256], s)).cpu() for k in range(0, len(v[0]), 256)])
        m.train(); t = v[2]; dz = ((y[:, 0] - t[:, 0]).abs() * 10); cls = ((y[:, 1:5] > 0).float() == t[:, 1:5]); rr = ((y[:, 5:] - t[:, 5:]).abs() * torch.tensor([5.0, 10.0]))[t[:, 4] > 0]
        bad = [v[3][i] for i in range(len(t)) if dz[i] > 2 or not bool(cls[i].all())]
        return "高さ 2cm 超え %d/%d | 本 %d モカ %d 柄 %d 縁 %d の誤り | 縁の半径 最大 %.1fcm 高さ 1cm 超え %d/%d" % (int((dz > 2).sum()), len(t), *[int((~cls[:, k]).sum()) for k in range(4)], float(rr[:, 0].max()) if len(rr) else 0, int((rr[:, 1] > 1).sum()), len(rr)), bad
    if os.environ.get("KN_EVAL"):   # 学習せず、既存の網を検証の置き場で測る(11/20 Pod)
        m.load_state_dict(torch.load(os.environ["KN_EVAL"], map_location="cpu")["net"]); import collections
        for d, v in VA.items():
            for s_ in (.0, .03, .06): r, bad = ev(v, s_); print(d, "見当のずれ %dcm:" % (s_ * 100), r, dict(collections.Counter(bad).most_common(8)), flush=True)
        print("KN_EVAL_DONE"); sys.exit()
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; y = m(F[b].float().to(dev), g_of(P[b], a.noise)); t = Y[b].to(dev)
            loss = nn.functional.smooth_l1_loss(y[:, 0], t[:, 0], beta=.1) * 4 + nn.functional.binary_cross_entropy_with_logits(y[:, 1:5], t[:, 1:5], pos_weight=pw) + (nn.functional.smooth_l1_loss(y[:, 5], t[:, 5], beta=.1) + nn.functional.smooth_l1_loss(y[:, 6], t[:, 6], beta=.1)) * 2; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 20 == 19 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " || ".join(d + ": " + ev(v, a.noise)[0] for d, v in VA.items()), flush=True)
    import collections
    for d, v in VA.items():
        for s in (.03, .06): r, bad = ev(v, s); print(d, "見当のずれ %dcm:" % (s * 100), r, dict(collections.Counter(bad).most_common(8)), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref}, a.out); print("KIND_NET_DONE", flush=True)

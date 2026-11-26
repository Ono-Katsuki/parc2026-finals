#!/usr/bin/env python3
"""★ 11/18 什器の表(policy_server の FXT: Qwen が答えた部位の名前 → 型と手首の向き)を学習した網に置き換える。
   入力は物の種類の網と同じ(t=0 の正面の絵の DINO 格子 + 触れる点の見当)。出力 = [型 0 什器でない / 1 押す / 2 開いた指で引く / 3 つまんで弧 の 4 ロジット, 手首 90° のロジット]。
   ラベルは sim の本当の部位(gt_fx の mode・yaw)と、掴んで置く課題の物の点(= 型 0)。Qwen の答えは使わない。
   検証: 学習から丸ごと抜いた場面(HO)・gt_fx_r・学習外の掴んで置く課題(gt_u40・gt_view_ho は全部 型 0 のはず)。
   usage: fx_net.py --out kindd/fx1.pt [--noise .08]   印 FX_NET_DONE"""
import argparse, glob, json, sys, os, collections
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_net import Enc, GMU, GSD
from kind_net import KindNet
HO = () if os.environ.get("FX_ALL") else ("SCENE2_open_the_top_drawer", "SCENE5_close_the_top_drawer", "SCENE9_turn_on_the_stove")   # FX_ALL=1: 抜かずに全場面で学習(提出用)   # 場面ごと抜く(引く・押す・つまみ)。電子レンジは 1 場面しか無いので抜けない
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=1500); ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--noise", type=float, default=.08); ap.add_argument("--ref", default="work/t3sub_k/model_weights/yaw.pt"); a = ap.parse_args()
    dev = "mps"; torch.manual_seed(0); rng = np.random.default_rng(0); enc = Enc(a.ref, dev)
    def load(dirs, per, keep=lambda t: True):
        I, P, Y, N = [], [], [], []
        for d in dirs:
            fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); fs = [fs[i] for i in rng.permutation(len(fs))[:per]]
            for f in fs:
                try:
                    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); w = m["world"]; w = eval(w) if isinstance(w, str) else w; p = w["obj"]; n = m["obj_name"]
                except Exception: continue
                if not n or p is None or not keep(m["task"]) or np.asarray(z["image"]).mean() < 5: continue
                fx = "gt_fx" in d; I.append(z["image"]); P.append(p); Y.append([int(m["mode"]) if fx else 0, float(fx and abs(float(m["yaw"]) - 90) < 1)]); N.append(n.lower() + ("|" + m["task"][2:40] if fx else ""))
        I = np.stack(I); F = torch.cat([enc(I[k:k + 32]).cpu().half() for k in range(0, len(I), 32)]); return F, np.asarray(P, np.float32), torch.as_tensor(np.asarray(Y, np.float32)), N
    FXD = ["gt_fx", "gt_fx2"] + os.environ.get("FX_MORE", "").split()   # FX_MORE="gt_fx_v": 摂動つきの什器の画を足す
    ho = lambda t: any(h in t for h in HO)
    A = load(FXD, 9999, lambda t: not ho(t)); B = load(["gt_view", "gt_view2", "gt_pool", "gt_cover", "gt_t3d", "gt_train", "gt_cad", "gt_off", "gt_view_nz"], a.per)
    F = torch.cat([A[0], B[0]]); P = np.concatenate([A[1], B[1]]); Y = torch.cat([A[2], B[2]]); n = len(F)
    VA = {**({"抜いた場面": load(FXD, 9999, ho)} if HO else {}), "gt_fx_r": load(["gt_fx_r"], 99), "gt_u40": load(["gt_u40"], 400), "gt_view_ho": load(["gt_view_ho"], 400)}
    print("学習", n, "枚 | 型", dict(sorted(collections.Counter(Y[:, 0].int().tolist()).items())), "90°", int(Y[:, 1].sum()), "| 検証", {k: len(v[0]) for k, v in VA.items()}, flush=True)
    cw = torch.as_tensor([(n / (4.0 * max(1, int((Y[:, 0] == k).sum())))) ** float(os.environ.get("FX_CWP", 1)) for k in range(4)], device=dev, dtype=torch.float32).clamp(max=10)   # FX_CWP=.5: 重みを平方根に(什器でない側の誤認を減らす)
    m = KindNet(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s):
        m.eval()
        with torch.no_grad(): y = torch.cat([m(v[0][k:k + 256].float().to(dev), g_of(v[1][k:k + 256], s)).cpu() for k in range(0, len(v[0]), 256)])
        m.train(); t = v[2]; c = y[:, :4].argmax(1); e1 = c != t[:, 0].long(); e2 = ((y[:, 4] > 0).float() != t[:, 1]) & (t[:, 0] == 1)
        return "型の誤り %d/%d 向きの誤り %d/%d" % (int(e1.sum()), len(t), int(e2.sum()), int((t[:, 0] == 1).sum())), [v[3][i] + "→%d" % int(c[i]) for i in range(len(t)) if e1[i] or e2[i]]
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; y = m(F[b].float().to(dev), g_of(P[b], a.noise * float(rng.uniform(.2, 1)))); t = Y[b].to(dev); p1 = t[:, 0] == 1
            loss = nn.functional.cross_entropy(y[:, :4], t[:, 0].long(), weight=cw) + (nn.functional.binary_cross_entropy_with_logits(y[p1, 4], t[p1, 1]) if bool(p1.any()) else 0.0); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss) * len(b)
        if ep % 20 == 19 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " || ".join(d + ": " + ev(v, .03)[0] for d, v in VA.items()), flush=True)
    for d, v in VA.items():
        for s in (.0, .03, .08): r, bad = ev(v, s); print(d, "見当のずれ %dcm:" % (s * 100), r, dict(collections.Counter(bad).most_common(6)), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "out": "type4+yaw90"}, a.out); print("FX_NET_DONE", flush=True)

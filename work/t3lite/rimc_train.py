#!/usr/bin/env python3
"""★ 11/22 縁の中心の網(rimc): 手首の絵 + 状態 + 物の見当 → [指の閉じる向きに見た壁の中心(手の中心から、cm), 壁が指のあいだにあるか(ロジット), 予備]。
   手本は rimc_collect.py(規則で作る。学習側の配置だけ)。特徴は提出サーバの near と同じ道(model_weights の dinov2・near.pt の P/pmu/sc/G・手首 128px → G*14 へ拡大)で作るので、
   サーバでは near のために計算済みの特徴をそのまま使える(DINO の追加の計算なし)。網の形もサーバの _NRef(d=32, dc=11, 出力 3)と同じ。
   usage: rimc_train.py feats --data D [D2 ...] --out F.npz [--form work/t3sub_kzs15fdcgys]     印 RIMC_FEATS_DONE
          rimc_train.py train --feats F.npz --out rimc.pt [--epochs 25] [--hold 文字列,..]      印 RIMC_TRAIN_DONE
   検証: --hold に名前の一部を渡した課題(既定: 物の種類ごとに 1〜2 課題)は学習に使わず、|s の誤差| の中央値・90% 点(mm)と valid の正答率を出す。"""
import argparse, io, sys, zlib
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); from near_ref_net import NRef
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--data", nargs="*"); ap.add_argument("--out"); ap.add_argument("--feats"); ap.add_argument("--form", default="work/t3sub_kzs15fdcgys")
ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--hold", default=""); ap.add_argument("--noise", type=float, default=.35); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--hy", type=float, default=0.0); ap.add_argument("--ax", type=float, default=0.0)   # ★ 11/23 --ax w: 予備の出力[2] に「筒の軸 − 手 の横(指に直角 = 世界 x、cm)」を重み w で教える(--hy とは同時に使わない)   # ★ 11/23 --hy w: 予備の出力[2] に「取っ手の向きの y 成分」(原点 − 筒の軸 の向き。椀は 0)を重み w で教える
a = ap.parse_args(); dev = "mps" if torch.backends.mps.is_available() else "cpu"

if a.mode == "feats":
    from transformers import AutoModel
    W_ = Path(a.form) / "model_weights"; N = torch.load(W_ / "near.pt", map_location="cpu", weights_only=False); G = int(N["G"]); P = torch.as_tensor(np.asarray(N["P"]), device=dev).float(); pmu = torch.as_tensor(np.asarray(N["pmu"]), device=dev).float()
    dino = AutoModel.from_pretrained(str(W_ / "dinov2")).to(dev).eval(); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    fs = sorted(f for d in a.data for f in Path(d).glob("*.npz")); rng = np.random.default_rng(a.seed); n = sum(len(np.load(f, allow_pickle=True)["lab"]) for f in fs); print("回", len(fs), "コマ", n, flush=True)
    Wm = np.lib.format.open_memmap(a.out + ".W.npy", mode="w+", dtype=np.float16, shape=(n, G, G, int(P.shape[0]))); S8, E, O, L, T, NZ, AX, YW = [], [], [], [], [], [], [], []; names = []; i = 0
    for fi, f in enumerate(fs):
        z = np.load(f, allow_pickle=True); k = len(z["lab"]); tn = f.name.rsplit("_", 1)[0]
        if tn not in names: names.append(tn)
        ims = np.stack([np.asarray(Image.open(io.BytesIO(b.tobytes())).convert("RGB")) for b in z["w"]]).astype(np.float32)
        nz = rng.random() < a.noise; sg = rng.uniform(.005, .02) if nz else 0.0   # 回ごとに、公式の観測ノイズと同じ形(N(0, 255σ))を絵に掛ける
        if nz: ims = np.clip(ims + rng.normal(0, 255 * sg, ims.shape), 0, 255).astype(np.float32)
        with torch.no_grad():
            for j in range(0, k, 16):   # ★ 11/22 束はいつも 16(端数は最後のコマで埋めて捨てる)。束の形が回ごとに変わると MPS の内部の置き場が膨らみ、スワップ 14GB・空き 2GB まで行った
                c_ = ims[j:j + 16]; m_ = len(c_); c_ = np.concatenate([c_, np.repeat(c_[-1:], 16 - m_, 0)]) if m_ < 16 else c_
                x = torch.as_tensor(c_, device=dev).permute(0, 3, 1, 2) / 255
                x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - MEAN) / STD
                h = ((dino(pixel_values=x).last_hidden_state[:, 1:] - pmu) @ P.T).reshape(-1, G, G, P.shape[0])
                Wm[i + j:i + j + m_] = h[:m_].float().cpu().numpy().astype(np.float16)
        S8.append(z["s8"]); E.append(z["e"]); O.append(z["o"]); L.append(z["lab"]); T += [names.index(tn)] * k; NZ += [sg] * k; AX += [z["ax"]] * k; YW += [float(z["yaw"])] * k; i += k
        if dev == "mps" and fi % 10 == 0: torch.mps.empty_cache()
        if fi % 50 == 0: print(fi, i, flush=True)
    Wm.flush(); np.savez(a.out, S=np.concatenate(S8), E=np.concatenate(E), O=np.concatenate(O), L=np.concatenate(L), T=np.array(T), NZ=np.array(NZ, np.float32), AX=np.stack(AX), YW=np.array(YW, np.float32), names=np.array(names), G=G)
    print("RIMC_FEATS_DONE", i, flush=True); sys.exit(0)

Z = np.load(a.feats, allow_pickle=True); W = np.load(a.feats + ".W.npy", mmap_mode="r"); S, E, O, L, T = Z["S"].astype(np.float32), Z["E"], Z["O"], Z["L"], Z["T"]; names = [str(v) for v in Z["names"]]; G = int(Z["G"])
N = torch.load(Path(a.form) / "model_weights" / "near.pt", map_location="cpu", weights_only=False); mu, sd, sc = np.asarray(N["mu"], np.float32), np.asarray(N["sd"], np.float32), float(N["sc"])   # 状態の正規化・特徴の縮尺は near と同じ(サーバの h をそのまま使うため)
hold = [h for h in a.hold.split(",") if h]
if not hold:   # 既定: 種類ごとに課題を 1〜2 つ抜く(名前の CRC で決める = 毎回同じ)
    kind = lambda n: next((k for k in ("red_mug", "porcelain_mug", "white_yellow_mug", "yellow_and_white_mug", "white_bowl", "black_bowl") if k in n), "mug" if "mug" in n else "bowl")
    fam = lambda n: n[2:] if n[1:2] == "_" else n   # A_・E_ などの頭文字違いは同じ場面・同じ種の配置 → 家族ごと抜く
    by = {}
    for n in names: by.setdefault(kind(n), set()).add(fam(n))
    hf = set()
    for k, v in by.items(): v = sorted(v, key=lambda n: zlib.crc32(n.encode())); hf |= set(v[:max(1, len(v) // 5)])
    hn = {n for n in names if fam(n) in hf}
    print("種類ごとの家族数", {k: len(v) for k, v in by.items()})
else: hn = {n for n in names if any(h in n for h in hold)}
print("検証に抜く課題", len(hn), [n[:60] for n in sorted(hn)][:12], flush=True)
va = np.isin(T, [names.index(n) for n in hn]); tr = ~va; print("学習コマ", int(tr.sum()), "検証コマ", int(va.sum()), "valid の割合", round(float(L[:, 2].mean()), 3), flush=True)
pr_true = ((O - E) * 10).astype(np.float32)
_d = (O[:, :2] - Z["AX"][:, :2]).astype(np.float64); _r = np.hypot(_d[:, 0], _d[:, 1]); HY = np.where(_r > .008, _d[:, 1] / np.maximum(_r, 1e-6), 0.0).astype(np.float32); HX = np.where(_r > .008, _d[:, 0] / np.maximum(_r, 1e-6), 0.0).astype(np.float32)   # 取っ手つきのマグは原点が筒の軸から取っ手の側へ 13〜20mm(椀は 0.1mm)
AXX = ((Z["AX"][:, 0] - E[:, 0]) * 100).astype(np.float32)   # 筒の軸 − 手 の横[cm]
assert not (a.hy and a.ax)
tgt = np.c_[L[:, 0] * 100, L[:, 2], AXX if a.ax else HY].astype(np.float32)
torch.manual_seed(a.seed); net = NRef(W.shape[-1], G=G).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
itr = np.where(tr)[0]; iva = np.where(va)[0]; bs = 128; steps = a.epochs * (len(itr) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); rng = np.random.default_rng(a.seed)
mu_t, sd_t = torch.as_tensor(mu, device=dev), torch.as_tensor(sd, device=dev)


def batch(ix, noise=True):
    ix = np.sort(ix); w = torch.as_tensor(np.asarray(W[ix]).astype(np.float32), device=dev).permute(0, 3, 1, 2) / sc
    pr = pr_true[ix] + (rng.normal(0, 1, (len(ix), 3)) * [.10, .10, .05] if noise else 0)   # 物の見当の誤差: 水平 σ1cm・高さ σ0.5cm(×10 の単位)
    c = torch.cat([(torch.as_tensor(S[ix], device=dev) - mu_t) / sd_t, torch.as_tensor(pr.astype(np.float32), device=dev)], 1)
    return w, c, torch.as_tensor(tgt[ix], device=dev)


def loss_of(y, t):
    d = (y[:, 0] - t[:, 0]).abs(); ls = torch.where(d < .5, d ** 2, d - .25); v = t[:, 1]
    return (ls * v).sum() / v.sum().clamp(min=1) + .5 * torch.nn.functional.binary_cross_entropy_with_logits(y[:, 1], v) + (a.hy * torch.nn.functional.smooth_l1_loss(y[:, 2], t[:, 2], beta=.2) if a.hy else 0.0) + (a.ax * (torch.nn.functional.smooth_l1_loss(y[:, 2], t[:, 2], beta=.5, reduction="none") * v).sum() / v.sum().clamp(min=1) if a.ax else 0.0)


def evaluate(tag):
    net.eval(); Y = []
    with torch.no_grad():
        for j in range(0, len(iva), 256): w, c, t = batch(iva[j:j + 256], noise=True); Y.append(net(w, c).float().cpu().numpy())
    net.train(); Y = np.concatenate(Y); v = L[iva, 2] > .5; err = np.abs(Y[:, 0] - L[iva, 0] * 100) * 10; pv = Y[:, 1] > 0
    low = v & (L[iva, 4] < .03); msg = f"{tag} 検証: valid の正答 {float((pv == v).mean()):.3f} | |s 誤差| 中央 {np.median(err[v]):.1f}mm 90% {np.percentile(err[v], 90):.1f}mm | 縁の上 3cm 以内 中央 {np.median(err[low]):.1f} 90% {np.percentile(err[low], 90):.1f} (n={int(low.sum())})"
    if a.hy:
        hy = HY[iva]; mg = np.hypot(hy, HX[iva]) > .5; eh = np.abs(Y[:, 2] - hy); st_ = mg & (np.abs(hy) > .5)
        msg += f" | 取っ手の y: マグ |誤差| 中央 {np.median(eh[mg]):.2f} 90% {np.percentile(eh[mg], 90):.2f}・|y|>.5 の符号の正答 {float((np.sign(Y[st_, 2]) == np.sign(hy[st_])).mean()):.3f}(n={int(st_.sum())})・椀 |出力| 90% {np.percentile(np.abs(Y[~mg, 2]), 90):.2f} 最大 {np.abs(Y[~mg, 2]).max():.2f}・椀で |出力|>.5 {float((np.abs(Y[~mg, 2]) > .5).mean()):.4f}"
    if a.ax: ex = np.abs(Y[:, 2] - AXX[iva]) * 10; msg += f" | 軸の横: |誤差| 中央 {np.median(ex[v]):.1f}mm 90% {np.percentile(ex[v], 90):.1f}mm・縁の上 3cm 以内 中央 {np.median(ex[low]):.1f} 90% {np.percentile(ex[low], 90):.1f}・何もしないとき(|横|)中央 {np.median(np.abs(AXX[iva][v])) * 10:.1f} 90% {np.percentile(np.abs(AXX[iva][v]), 90) * 10:.1f}"
    print(msg, flush=True); return Y, err, v


k = 0
for ep in range(a.epochs):
    rng.shuffle(itr); tl = 0.0
    for j in range(0, len(itr) - bs + 1, bs):
        w, c, t = batch(itr[j:j + bs]); l = loss_of(net(w, c), t); opt.zero_grad(); l.backward(); opt.step(); k += 1; tl += float(l)
        if k < steps: sch.step()
    if ep % 4 == 3 or ep == a.epochs - 1: evaluate(f"ep {ep + 1} 損失 {tl / max(1, len(itr) // bs):.4f}")
Y, err, v = evaluate("最終")
for n in sorted(hn):   # 課題ごと(抜いた課題)
    m = (T[iva] == names.index(n)) & v
    if m.sum(): print(f"  {n[:70]:70s} n {int(m.sum()):4d} 中央 {np.median(err[m]):.1f}mm 90% {np.percentile(err[m], 90):.1f}mm 偏り {np.mean((Y[:, 0] - L[iva, 0] * 100)[m]) * 10:+.1f}mm")
torch.save(dict(net=net.state_dict(), mu=N["mu"], sd=N["sd"], sc=sc, d=int(W.shape[-1]), G=G, epoch=a.epochs, hold=sorted(hn), hy=bool(a.hy), ax=bool(a.ax), note="rimc: out[0] = 壁の中心(手の中心から世界 +y、cm)・out[1] = valid ロジット・out[2] = 取っ手の向きの y 成分(hy=True のときだけ学習)。特徴は near.pt の P/pmu/sc"), a.out)
if a.hy or a.ax: np.savez(a.out + ".va.npz", Y=Y, iva=iva)   # 検証コマの出力(分析用)
print("RIMC_TRAIN_DONE", a.out, flush=True)

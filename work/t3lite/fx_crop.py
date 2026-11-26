#!/usr/bin/env python3
"""★ 11/21 什器の「触れる点 A」の詰め(仮説の検証 → 対で勝てばサーバへ): 読み手(4 本目の Qwen)の答えの画素のまわりを切り出し、DINOv2-small(凍結)+ 小さな頭で本当の点の位置を答える。
   動機(r3x 11/21 14:06・14:20): 全部重ねの什器は読み手の点の誤差で決まる(通しの成功 中央 0.9cm・失敗 1.8cm)。読み手の教え直しで机上 3.19 → 1.24cm まで来たが、通しは 9/24 のまま本ごとに入れ替わる = 1cm を切る精度が要る。
   読み手は 448px に縮めた全体の絵を 0〜1000 の目盛りで答える。この網は元の 128px の絵を 8 倍に拡大して見る。どの部位かは読み手が決め、この網は精度だけを足す(全課題に同じ学習済みの経路。課題名・観測での分岐は無い)。
   入力: 上下を返した正面の絵(行 = v。yaw_crop.py・サーバの _yc と同じ)・切り出しの中心(読み手の A の画素)・半幅・条件(型 1/2/3 の one-hot + 読み手の A→B の向き = 画素の単位ベクトル)。
   出力: 切り出しの座標(±1 = 半幅)での本当の A。格子 16×16 の重み(softmax)×(格子の位置 + 格子ごとの直し)の和。
   学習: gt_fx_a7・gt_fx_a9(評価と同じ作りの全部重ね。画素のラベルは丸めなしで、カメラ行列の射影と一致することを確かめてある)。中心 = 本当の点 + 乱れ(読み手の誤差に似せる: 正規 σ 2px と 一様 ±0.85 半幅 を半々)。
   評価: 取り置き(gt_fx_a8ho など)で、読み手の実際の答え(Pod の qv8.py の出力 qv_<名>.json の ans)から出発して A の水平の誤差[cm]を前後で比べる。
   usage: 学習  fx_crop.py --re <置き場> --tr gt_fx_a7,gt_fx_a9 --ho gt_fx_a8ho --qv out/qv_ft24a_s2000.json[,…] --out out/fxc_a.pt [--half 14] [--epochs 40] [--aug]
          評価  fx_crop.py --re <置き場> --ho gt_fx_a8ho --qv <json>[,…] --load <fxc.pt>
   ★ 学習は cuda か cpu だけ(Mac の MPS は通しのサーバの Qwen を遅らせ、8 秒の待ち切れで対が崩れる → 使わない)。印 FXCROP_DONE"""
import os, sys, json, re, glob, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_crop import Enc, back, RES, photo
G = RES // 14
class FxHead(nn.Module):   # f [B, 384, 16, 16]・c [B, 5] → [B, 2](切り出しの座標の u, v)
    def __init__(s, d=384, w=128, p=.1, nc=5):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + nc, w, 1), nn.GELU(), nn.Dropout2d(p), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.off = nn.Conv2d(w, 2, 1)
        g = (torch.arange(G).float() + .5) / G * 2 - 1; s.register_buffer("gx", g[None, :].expand(G, G).reshape(1, -1).clone(), persistent=False); s.register_buffer("gy", g[:, None].expand(G, G).reshape(1, -1).clone(), persistent=False)
    def forward(s, f, c):
        x = s.c(torch.cat([f, c[:, :, None, None].expand(-1, -1, G, G)], 1)); a = torch.softmax(s.att(x).flatten(1), -1); o = s.off(x).flatten(2)
        return torch.stack([(a * (s.gx + o[:, 0])).sum(-1), (a * (s.gy + o[:, 1])).sum(-1)], 1)
def load(re_, spec):   # → 絵(上下を返した)・A と B の画素 (u, v)・型・カメラ行列・A の世界座標・名前
    IM, UV, UVT, MODE, CM, PW, NM = [], [], [], [], [], [], []
    for d in spec.split(","):
        fs = sorted(glob.glob(os.path.join(re_, d, "*.npz")))
        for f in fs:
            z = np.load(f, allow_pickle=False); me = json.loads(str(z["meta"][()]))
            if me.get("mode", 0) not in (1, 2, 3): continue
            (r, c), (rt, ct) = me["pix_rowcol"]["obj"], me["pix_rowcol"]["tgt"]
            IM.append(z["image"][::-1].copy()); UV.append([c, r]); UVT.append([ct, rt]); MODE.append(me["mode"]); CM.append(z["cm"]); PW.append(me["world"]["obj"]); NM.append((os.path.basename(d.rstrip("/")), os.path.basename(f)))
        print(f"  {d}: {len(fs)} 枚", flush=True)
    return dict(IM=torch.as_tensor(np.stack(IM)), UV=np.array(UV, np.float64), UVT=np.array(UVT, np.float64), MODE=np.array(MODE), CM=np.stack(CM).astype(np.float64), PW=np.array(PW, np.float64), NM=NM)
def cond_of(mode, d):   # 型の one-hot + 向き(単位ベクトル。無ければ 0)
    c = np.zeros((len(mode), 5), np.float32); c[np.arange(len(mode)), np.asarray(mode) - 1] = 1; n = np.linalg.norm(d, axis=1, keepdims=True); c[:, 3:] = np.where(n > 1e-6, d / np.maximum(n, 1e-6), 0); return c
def reader_px(ans, key, H=128, W=128):   # 読み手の答え → (画素 (u, v), 高さ[m])。サーバの d3 と同じ読み
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans or "")
    if not m: return None
    c, r, z = [float(m.group(k)) for k in (1, 2, 3)]; return np.array([W - 1 - c / 1000 * W, r / 1000 * H]), z / 1000
def refine(net, enc, IM, c, cond, half, passes, dev, bs=256):   # 中心 c [n,2](画素)→ 詰めた画素。passes 回くり返す
    c = np.array(c, np.float64); I = torch.eye(2, device=dev)[None]
    for _ in range(passes):
        out = []
        for i in range(0, len(c), bs):
            x = IM[i:i + bs].to(dev).permute(0, 3, 1, 2).float() / 255; B = len(x)
            with torch.no_grad(): y = net(enc.feat(enc.crop(x, torch.as_tensor(c[i:i + bs], device=dev, dtype=torch.float32), torch.full((B,), float(half), device=dev), I.expand(B, 2, 2))), torch.as_tensor(cond[i:i + bs], device=dev))
            out.append(y.float().cpu().numpy())
        c = c + np.concatenate(out) * half
    return c
def stat(lab, e):
    e = np.asarray(e); return f"{lab} 中央 {np.median(e):.2f}cm 平均 {e.mean():.2f} 1cm 以内 {np.mean(e <= 1):.2f} 2cm 以内 {np.mean(e <= 2):.2f} 6cm 超 {np.mean(e > 6):.2f}"
def ho_eval(net, enc, HO, qvs, half, dev, tag=""):   # 読み手の実際の答えから出発して前後を比べる
    net.eval(); res = {}
    for qp in qvs:
        ix = {n: i for i, n in enumerate(HO["NM"])}; R = [r for r in json.load(open(qp)) if (r["d"], r["f"]) in ix]; sel, c0, zz, dd = [], [], [], []
        for r in R:
            a = reader_px(r["ans"], "pick"); b = reader_px(r["ans"], "place")
            if a is None: continue
            sel.append(ix[(r["d"], r["f"])]); c0.append(a[0]); zz.append(a[1]); dd.append(b[0] - a[0] if b is not None else np.zeros(2))
        if not sel: print(f"  {os.path.basename(qp)}: 取り置きと合う行が無い"); continue
        sel = np.array(sel); c0 = np.array(c0); zz = np.array(zz); cond = cond_of(HO["MODE"][sel], np.array(dd)); CMs = HO["CM"][sel]; tr = HO["PW"][sel][:, :2]; IM = HO["IM"][sel]
        err = lambda c: np.linalg.norm(back(CMs, c, zz) - tr, axis=1) * 100
        e0 = err(c0); c1 = refine(net, enc, IM, c0, cond, half, 1, dev); e1 = err(c1); c2 = refine(net, enc, IM, c1, cond, half, 1, dev); e2 = err(c2); ez = np.linalg.norm(back(CMs, HO["UV"][sel], zz) - tr, axis=1) * 100
        print(f"  {tag}{os.path.basename(qp)} {len(sel)} 枚: {stat('読み手', e0)}\n      {stat('1 回', e1)} | 悪化 0.5cm 超 {int((e1 > e0 + .5).sum())} 改善 0.5cm 超 {int((e1 < e0 - .5).sum())}\n      {stat('2 回', e2)} | 悪化 0.5cm 超 {int((e2 > e0 + .5).sum())} 改善 0.5cm 超 {int((e2 < e0 - .5).sum())}(画素が完全でも高さの答えの分 中央 {np.median(ez):.2f}cm)", flush=True)
        for m in (1, 2, 3):
            k = HO["MODE"][sel] == m
            if k.any(): print(f"      型 {m} n {int(k.sum()):3d}: 読み手 {np.median(e0[k]):.2f} → 1 回 {np.median(e1[k]):.2f} → 2 回 {np.median(e2[k]):.2f}cm(2cm 以内 {np.mean(e0[k] <= 2):.2f} → {np.mean(e2[k] <= 2):.2f}・1cm 以内 {np.mean(e0[k] <= 1):.2f} → {np.mean(e2[k] <= 1):.2f})", flush=True)
        res[os.path.basename(qp)] = dict(n=int(len(sel)), e0=e0.tolist(), e1=e1.tolist(), e2=e2.tolist(), names=[HO["NM"][i] for i in sel])
    net.train(); return res
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--re", default="."); ap.add_argument("--tr", default=""); ap.add_argument("--ho", default="gt_fx_a8ho"); ap.add_argument("--qv", default=""); ap.add_argument("--out", default=""); ap.add_argument("--load", default="")
    ap.add_argument("--half", type=float, default=14.0); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--aug", action="store_true"); ap.add_argument("--sig", type=float, default=2.0); ap.add_argument("--pu", type=float, default=.5); ap.add_argument("--ur", type=float, default=.85); ap.add_argument("--w", type=int, default=128); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--dump", default=""); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": torch.set_num_threads(int(os.environ.get("FXC_THREADS", 4)))
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); g = torch.Generator(device=dev); g.manual_seed(a.seed); enc = Enc(dev); qvs = [q for q in a.qv.split(",") if q]
    print("取り置き", flush=True); HO = load(a.re, a.ho)
    if a.load:
        ck = torch.load(a.load, map_location="cpu"); net = FxHead(w=ck.get("w", 128)).to(dev); net.load_state_dict(ck["net"]); res = ho_eval(net, enc, HO, qvs, ck["half"], dev)
        if a.dump: json.dump(res, open(a.dump, "w"))
        print("FXCROP_DONE"); sys.exit(0)
    print("学習", flush=True); TR = load(a.re, a.tr); n = len(TR["UV"]); IM = TR["IM"].to(dev); net = FxHead(w=a.w).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); spe = n // a.bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=.1); I = torch.eye(2, device=dev)[None]; tdir = TR["UVT"] - TR["UV"]
    print(f"学習 {n} 枚・半幅 {a.half}px・{a.epochs} 周 × {spe} step・水増し {a.aug}・乱れ σ {a.sig}px 一様 {a.pu} ±{a.ur}・幅 {a.w}・装置 {dev}", flush=True)
    for ep in range(a.epochs):
        perm = rng.permutation(n); tot = 0.0
        for i in range(spe):
            ix = perm[i * a.bs:(i + 1) * a.bs]; B = len(ix); h = a.half * rng.uniform(.9, 1.1, B)
            j = np.where(rng.random((B, 1)) < 1 - a.pu, rng.normal(0, a.sig, (B, 2)), rng.uniform(-a.ur, a.ur, (B, 2)) * h[:, None]); j = np.clip(j, -.9 * h[:, None], .9 * h[:, None]); c = TR["UV"][ix] + j
            th = np.arctan2(tdir[ix, 1], tdir[ix, 0]) + np.where(rng.random(B) < .05, rng.uniform(-np.pi, np.pi, B), rng.normal(0, np.radians(5), B)); cond = cond_of(TR["MODE"][ix], np.stack([np.cos(th), np.sin(th)], 1))
            x = IM[torch.as_tensor(ix, device=dev)].permute(0, 3, 1, 2).float() / 255; cr = enc.crop(x, torch.as_tensor(c, device=dev, dtype=torch.float32), torch.as_tensor(h, device=dev, dtype=torch.float32), I.expand(B, 2, 2))
            if a.aug: cr = photo(cr, g)
            y = net(enc.feat(cr), torch.as_tensor(cond, device=dev)); loss = torch.nn.functional.smooth_l1_loss(y, torch.as_tensor(-j / h[:, None], device=dev, dtype=torch.float32), beta=.03)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        if (ep + 1) % 20 == 0 or ep == a.epochs - 1:
            print(f"周 {ep + 1} 損失 {tot / spe:.4f}", flush=True); ho_eval(net, enc, HO, qvs, a.half, dev, tag=f"[{ep + 1}] ")
    torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "half": a.half, "res": RES, "w": a.w, "sig": a.sig, "pu": a.pu, "ur": a.ur, "tr": a.tr, "epochs": a.epochs, "aug": bool(a.aug)}, a.out); print("保存", a.out); print("FXCROP_DONE")

#!/usr/bin/env python3
"""★ 11/19 什器の網に指示文も読ませる(ユーザー案)。根拠: fx_net は「什器を動かす課題か・掴んで置く課題か」を画と点だけで決めようとして、引き出しのそばの黒い椀を什器と誤認(8/257)。決めているのは指示文。
   入力 = t=0 の正面の絵の DINO 格子 + 触れる点の見当 + 指示文(Qwen の単語埋め込みの平均 1024 次元。凍結、網の中で線形に落とす)。出力 = [型 0/1/2/3 の 4 ロジット, 手首 90° のロジット]。
   什器の指示文は 8 通りしか無い → 学習時に言い換え(TR の型)を掛け、検証は学習に使わない言い換え(VA の型)で。什器の画 + 掴んで置く指示文 = 型 0 の例も作る。
   usage: fx_net5.py --out kindd/fx5.pt   env: FX_ALL=1(場面を抜かない)   印 FX_NET_DONE"""
import argparse, glob, json, sys, os, collections, re
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yaw_net import Enc, GMU, GSD
class FxNet(nn.Module):
    def __init__(s, d=32, w=48, p=.2, dt=1024, t=24):
        super().__init__(); s.t = nn.Sequential(nn.LayerNorm(dt), nn.Dropout(p), nn.Linear(dt, t), nn.GELU()); s.c = nn.Sequential(nn.Conv2d(d + 3 + t, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3 + t, 64), nn.GELU(), nn.Linear(64, 5))
    def forward(s, f, g, e):
        g = torch.cat([g, s.t(e)], 1); x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
HO = () if os.environ.get("FX_ALL") else ("SCENE2_open_the_top_drawer", "SCENE5_close_the_top_drawer", "SCENE9_turn_on_the_stove")
SYN = {"open": (["open", "pull open", "slide open", "pull out"], ["draw out", "get open"]), "close": (["close", "shut", "push in", "push closed"], ["slide shut", "push shut"]),
       "turn on": (["turn on", "switch on", "start"], ["power on", "activate"]), "turn off": (["turn off", "switch off", "shut off"], ["power off", "deactivate"])}
WRAP = (["{}", "{}", "please {}", "could you {}", "{} now", "i want you to {}", "your task is to {}"], ["can you {}", "{} for me", "go ahead and {}", "the goal is to {}"])
def para(ins, r, va=False):   # 什器の指示文の言い換え(動詞・「of the cabinet」の有無・前置き)。va=True は学習に使わない型だけ
    k = int(va); s = ins.lower().strip()
    for v in ("turn on", "turn off", "open", "close"):
        if s.startswith(v): s = SYN[v][k][int(r.integers(len(SYN[v][k])))] + s[len(v):]; break
    if r.random() < .5: s = s.replace(" of the cabinet", "")
    if r.random() < .3: s = s.replace("the cabinet", "the wooden cabinet") if not va else s.replace("the cabinet", "the cupboard")
    return WRAP[k][int(r.integers(len(WRAP[k])))].format(s)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=3000); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--noise", type=float, default=.08); ap.add_argument("--ref", default="work/t3sub_k/model_weights/yaw.pt"); ap.add_argument("--qwen", default="work/t3lite/bake_ft20v"); a = ap.parse_args()
    dev = "mps"; torch.manual_seed(0); rng = np.random.default_rng(0); enc = Enc(a.ref, dev)
    from transformers import AutoTokenizer; from safetensors import safe_open
    tok = AutoTokenizer.from_pretrained(a.qwen); EMB = safe_open(a.qwen + "/model.safetensors", "pt").get_tensor("model.language_model.embed_tokens.weight").float(); _tc = {}
    def temb(s):
        s = s.lower().strip()   # 大文字・小文字は揃える(推論側も同じ)   # 指示文 → 単語埋め込みの平均(推論側は self.qwen.get_input_embeddings() の同じ表)
        if s not in _tc: _tc[s] = EMB[torch.as_tensor(tok(s, add_special_tokens=False)["input_ids"])].mean(0)
        return _tc[s]
    def load(dirs, per, keep=lambda t: True):
        I, P, Y, N, T = [], [], [], [], []
        for d in dirs:
            fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); fs = [fs[i] for i in rng.permutation(len(fs))[:per]]
            for f in fs:
                try:
                    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); w = m["world"]; w = eval(w) if isinstance(w, str) else w; p = w["obj"]; n = m["obj_name"]; ins = m["instruction"]
                except Exception: continue
                if not n or p is None or not ins or not keep(m["task"]) or np.asarray(z["image"]).mean() < 5: continue
                fx = "gt_fx" in d; I.append(z["image"]); P.append(p); Y.append([int(m["mode"]) if fx else 0, float(fx and abs(float(m["yaw"]) - 90) < 1)]); N.append(n.lower() + ("|" + m["task"][2:40] if fx else "")); T.append(ins)
        I = np.stack(I); F = torch.cat([enc(I[k:k + 32]).cpu().half() for k in range(0, len(I), 32)]); return F, np.asarray(P, np.float32), torch.as_tensor(np.asarray(Y, np.float32)), N, T
    ho = lambda t: any(h in t for h in HO); FXD = ["gt_fx", "gt_fx2", "gt_fx_v"]; NEG = ["gt_view", "gt_view2", "gt_pool", "gt_cover", "gt_t3d", "gt_train", "gt_cad", "gt_off", "gt_view_nz"]
    A = load(FXD, 9999, lambda t: not ho(t)); B = load(NEG, a.per); nA = len(A[0])
    F = torch.cat([A[0], B[0]]); P = np.concatenate([A[1], B[1]]); Y = torch.cat([A[2], B[2]]); T = A[4] + B[4]; n = len(F); isfx = np.arange(n) < nA; NT = sorted(set(B[4]))
    VA = {**({"抜いた場面": load(FXD, 9999, ho)} if HO else {}), "gt_fx_r": load(["gt_fx_r"], 99), "gt_u40": load(["gt_u40"], 400), "gt_view_ho": load(["gt_view_ho"], 400)}
    print("学習", n, "枚 | 型", dict(sorted(collections.Counter(Y[:, 0].int().tolist()).items())), "| 掴んで置く指示文", len(NT), "通り | 検証", {k: len(v[0]) for k, v in VA.items()}, flush=True)
    cw = torch.as_tensor([(n / (4.0 * max(1, int((Y[:, 0] == k).sum())))) ** .5 for k in range(4)], device=dev, dtype=torch.float32)
    m = FxNet(F.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); steps = a.epochs * ((n + 63) // 64); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g_of = lambda p, s: torch.as_tensor(((p + rng.normal(0, 1, p.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD, device=dev)
    def ev(v, s, mode):   # mode 0: 元の指示文 / 1: 什器は学習外の言い換え / 2: 什器の画に掴んで置く指示文(全部 型 0 が正解)
        m.eval(); fxm = np.array(["|" in x for x in v[3]]); ins = [para(t, rng, True) if (mode == 1 and f) else NT[int(rng.integers(len(NT)))] if (mode == 2 and f) else t for t, f in zip(v[4], fxm)]
        with torch.no_grad(): y = torch.cat([m(v[0][k:k + 256].float().to(dev), g_of(v[1][k:k + 256], s), torch.stack([temb(x) for x in ins[k:k + 256]]).to(dev)).cpu() for k in range(0, len(v[0]), 256)])
        m.train(); t = v[2].clone()
        if mode == 2: t[:, 0] = 0
        c = y[:, :4].argmax(1); e1 = c != t[:, 0].long(); e2 = ((y[:, 4] > 0).float() != t[:, 1]) & (t[:, 0] == 1)
        return "型の誤り %d/%d 向き %d/%d" % (int(e1.sum()), len(t), int(e2.sum()), int((t[:, 0] == 1).sum())), [v[3][i] + "→%d" % int(c[i]) for i in range(len(t)) if e1[i] or e2[i]]
    for ep in range(a.epochs):
        ix = rng.permutation(n); tot = 0.0
        for k in range(0, n, 64):
            b = ix[k:k + 64]; t = Y[b].clone(); ins = []
            for j, i in enumerate(b):
                if isfx[i] and rng.random() < .2: ins.append(NT[int(rng.integers(len(NT)))]); t[j, 0] = 0   # 什器の画 + 掴んで置く指示文 → 什器でない
                else: ins.append(para(T[i], rng) if isfx[i] else T[i])
            t = t.to(dev); y = m(F[b].float().to(dev), g_of(P[b], a.noise * float(rng.uniform(.2, 1))), torch.stack([temb(x) for x in ins]).to(dev)); p1 = t[:, 0] == 1
            loss = nn.functional.cross_entropy(y[:, :4], t[:, 0].long(), weight=cw) + (nn.functional.binary_cross_entropy_with_logits(y[p1, 4], t[p1, 1]) if bool(p1.any()) else 0.0); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss.detach()) * len(b)
        if ep % 20 == 19 or ep == a.epochs - 1: print(f"周 {ep + 1} 損失 {tot / n:.4f} | " + " || ".join(d + ": " + ev(v, .03, 0)[0] for d, v in VA.items()), flush=True)
    for d, v in VA.items():
        for s, md in ((.0, 0), (.08, 0), (.08, 1), (.08, 2)):
            if md and not any("|" in x for x in v[3]): continue
            r, bad = ev(v, s, md); print(d, "ずれ %dcm" % (s * 100), ("元の指示文", "学習外の言い換え", "掴んで置く指示文に差し替え")[md] + ":", r, dict(collections.Counter(bad).most_common(5)), flush=True)
    torch.save({"net": m.state_dict(), "d": int(F.shape[1]), "ref": a.ref, "out": "type4+yaw90", "txt": "mean_embed"}, a.out); print("FX_NET_DONE", flush=True)

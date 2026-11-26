#!/usr/bin/env python3
"""★ 11/18 Jev 化の見極め 2 回目(1 回目 jevq.py は「{ を出す位置」を読んでいて 8.2px。ユーザーの指示)。
   (a) 座標の直前の位置: 自分で `{"object": "<名前>", "pick": [` まで生成させ、その最後の位置の途中の層 → MLP で画素
   (b) 指し示す頭: (a) の位置の特徴を問い、画像トークンの特徴を鍵にした注意 → 重みつき平均の位置(+ 小さなずれ)
   学習 1200・学習外 gt_view_ho 177。生成は 1〜2px。どちらかが生成の 1.5 倍以内なら LoRA 回帰へ、遠ければ止める。
   usage: jevq2.py   出力 work/t3lite/jevq/feat2.npz・印 JEVQ2_DONE"""
import glob, json, os, re, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
S = "work/t3lite/"; M = S + "bake_ft20v"; dev = "mps"; LQ = [14, 18, 22]; LK = [14, 22]
proc = AutoProcessor.from_pretrained(M); mdl = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float16).to(dev).eval(); tok = proc.tokenizer
IMG = tok.convert_tokens_to_ids("<|image_pad|>")
def feat(raw, ins):
    q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448)); x = proc(text=[txt], images=[im], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.float16)
    with torch.no_grad(): g = mdl.generate(**x, max_new_tokens=24, do_sample=False)
    a = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True); m = re.search(r'"pick"\s*:\s*\[', a)
    if not m: return None
    x = proc(text=[txt + a[:m.end()]], images=[im], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.float16)
    with torch.no_grad(): o = mdl(**x, output_hidden_states=True)
    ip = (x["input_ids"][0] == IMG).nonzero()[:, 0]
    return np.stack([o.hidden_states[l][0, -1].float().cpu().numpy() for l in LQ]), np.stack([o.hidden_states[l][0, ip].float().cpu().numpy() for l in LK]).astype(np.float16)
def load(fs):
    Q, K, Y, N = [], [], [], []; sk = 0
    for f in fs:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); p = m.get("pix_rowcol", {}).get("obj")
        if p is None or z["image"].shape != (128, 128, 3): continue
        r = feat(np.asarray(z["image"], np.uint8), m["instruction"])
        if r is None: sk += 1; continue
        Q.append(r[0]); K.append(r[1]); Y.append(p); N.append(os.path.basename(f))
    print("  pick まで出なかった", sk, flush=True); return np.stack(Q), np.stack(K), np.asarray(Y, np.float32), N
rng = np.random.default_rng(0); tr = []
for d, n in (("gt_view", 350), ("gt_view2", 500), ("gt_pool", 175), ("gt_cover", 175)):
    fs = sorted(glob.glob(S + d + "/*.npz")); tr += [fs[i] for i in rng.permutation(len(fs))[:n]]
t0 = time.time(); Qv, Kv, Yv, Nv = load(sorted(glob.glob(S + "gt_view_ho/*.npz"))); print("学習外", len(Qv), "枚 1 枚 %.2f 秒 画像トークン" % ((time.time() - t0) / len(Qv)), Kv.shape, flush=True)
Qt, Kt, Yt, Nt = load(tr); print("学習", len(Qt), "枚", flush=True); np.savez(S + "jevq/feat2.npz", Qt=Qt.astype(np.float16), Kt=Kt, Yt=Yt, Qv=Qv.astype(np.float16), Kv=Kv, Yv=Yv, Nv=np.array(Nv))
del mdl; torch.mps.empty_cache()
def rep(nm, e, et): print(f"{nm}: 学習外 中央 {np.median(e):.1f}px 3px 以内 {(e < 3).mean():.2f} 10px 超 {(e > 10).mean():.2f} | 学習 中央 {np.median(et):.1f}px", flush=True)
def fit(net, fw, n, ep=150, lr=1e-3):
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05); Y = torch.tensor(Yt / 128).to(dev)
    for _ in range(ep):
        net.train(); ix = torch.randperm(n, device=dev)
        for j in range(0, n, 64): b = ix[j:j + 64]; loss = torch.nn.functional.smooth_l1_loss(fw(b, True), Y[b], beta=.02); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
for k, l in enumerate(LQ):   # (a) 座標の直前の位置 → MLP
    X = torch.tensor(Qt[:, k]); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Xv = ((torch.tensor(Qv[:, k]) - mu) / sd).to(dev)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 2)).to(dev); fit(net, lambda b, t: net(X[b]), len(X))
    with torch.no_grad(): rep(f"(a) 直前の位置 層 {l} MLP", np.linalg.norm(net(Xv).cpu().numpy() * 128 - Yv, axis=1), np.linalg.norm(net(X).cpu().numpy() * 128 - Yt, axis=1))
g = int(round(Kt.shape[2] ** .5)); assert g * g == Kt.shape[2], Kt.shape; cc = (torch.arange(g, dtype=torch.float32) + .5) / g
# Qwen が見るのは raw[::-1, ::-1] → トークンの格子(行 i, 列 j)は raw の (1-i, 1-j)。pix_rowcol は (r, c) ↔ raw の (127-r, c) → 正解の格子座標は 行 r/128・列 1-c/128
GR = torch.stack(torch.meshgrid(cc, 1 - cc, indexing="ij"), -1).reshape(-1, 2).to(dev)   # 各トークンの (r/128, c/128)
class Ptr(torch.nn.Module):
    def __init__(s, dq, dk, d=128):
        super().__init__(); s.q = torch.nn.Sequential(torch.nn.Linear(dq, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.k = torch.nn.Sequential(torch.nn.Linear(dk, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.o = torch.nn.Linear(d, 2); s.t = torch.nn.Parameter(torch.tensor(3.))
    def forward(s, q, k):
        kk = s.k(k); w = torch.softmax(s.t.exp() * torch.einsum("bd,bnd->bn", torch.nn.functional.normalize(s.q(q), dim=-1), torch.nn.functional.normalize(kk, dim=-1)), -1)
        return w @ GR + .1 * torch.tanh(s.o(torch.einsum("bn,bnd->bd", w, kk)))
for kq, lq in enumerate(LQ):
    for kk_, lk in enumerate(LK):   # (b) 指し示す頭
        X = torch.tensor(Qt[:, kq]); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Xv = ((torch.tensor(Qv[:, kq]) - mu) / sd).to(dev)
        K = torch.tensor(Kt[:, kk_]).float(); km, ks = K.mean((0, 1)), K.std((0, 1)) + 1e-6; K = ((K - km) / ks).to(dev); Kv_ = ((torch.tensor(Kv[:, kk_]).float() - km) / ks).to(dev)
        net = Ptr(X.shape[1], K.shape[2]).to(dev); fit(net, lambda b, t: net(X[b], K[b]), len(X), ep=80)
        with torch.no_grad(): rep(f"(b) 指し示す頭 問い 層 {lq} / 画像 層 {lk}", np.linalg.norm(net(Xv, Kv_).cpu().numpy() * 128 - Yv, axis=1), np.linalg.norm(torch.cat([net(X[j:j + 256], K[j:j + 256]) for j in range(0, len(X), 256)]).cpu().numpy() * 128 - Yt, axis=1))
        del K, Kv_
print("JEVQ2_DONE", flush=True)

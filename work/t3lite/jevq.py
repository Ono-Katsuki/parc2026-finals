#!/usr/bin/env python3
"""★ 11/18 見極め(ユーザーの指示= pai-final の改造 Jev: 途中の層 + 小さい頭、文字を生成しない)。
   学習済み Qwen(ft20v)を凍結したまま、質問の最後のトークンの途中の層の特徴 → 掴む物の画素(128 の画で row, col)を当てる頭だけを学習し、
   学習外(gt_view_ho 177 枚)で生成の答え(qview20.json の pk を本当の行列で画素へ)と比べる。
   usage: jevq.py   出力 work/t3lite/jevq/feat.npz・印 JEVQ_DONE"""
import glob, json, os, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
S = "work/t3lite/"; M = S + "bake_ft20v"; dev = "mps"; LY = [6, 10, 14, 18, 22, 24]
proc = AutoProcessor.from_pretrained(M); mdl = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float16).to(dev).eval()
def feat(raw, ins):
    q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448)); x = proc(text=[txt], images=[im], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.float16)
    with torch.no_grad(): o = mdl(**x, output_hidden_states=True)
    return np.stack([o.hidden_states[l][0, -1].float().cpu().numpy() for l in LY])
def load(fs):
    F, Y, N = [], [], []
    for f in fs:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); p = m.get("pix_rowcol", {}).get("obj")
        if p is None or z["image"].shape != (128, 128, 3): continue
        F.append(feat(np.asarray(z["image"], np.uint8), m["instruction"])); Y.append(p); N.append(os.path.basename(f))
    return np.stack(F), np.asarray(Y, np.float32), N
rng = np.random.default_rng(0); tr = []
for d, n in (("gt_view", 500), ("gt_view2", 800), ("gt_pool", 250), ("gt_cover", 250)):
    fs = sorted(glob.glob(S + d + "/*.npz")); tr += [fs[i] for i in rng.permutation(len(fs))[:n]]
t0 = time.time(); Fv, Yv, Nv = load(sorted(glob.glob(S + "gt_view_ho/*.npz"))); print("学習外", len(Fv), "枚 1 枚 %.2f 秒" % ((time.time() - t0) / len(Fv)), flush=True)
Ft, Yt, Nt = load(tr); print("学習", len(Ft), "枚", flush=True); np.savez(S + "jevq/feat.npz", Ft=Ft.astype(np.float16), Yt=Yt, Fv=Fv.astype(np.float16), Yv=Yv, Nv=np.array(Nv), LY=np.array(LY))
G = {r["f"]: r for r in json.load(open(S + "qview20.json"))} if os.path.exists(S + "qview20.json") else {}
for k, l in enumerate(LY):
    X = torch.tensor(Ft[:, k]); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Xv = ((torch.tensor(Fv[:, k]) - mu) / sd).to(dev); Y = torch.tensor(Yt / 128).to(dev)
    for nm, net in (("線形", torch.nn.Linear(X.shape[1], 2)), ("MLP", torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 2)))):
        net = net.to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); n = len(X)
        for ep in range(150):
            ix = torch.randperm(n, device=dev)
            for j in range(0, n, 64): b = ix[j:j + 64]; loss = torch.nn.functional.smooth_l1_loss(net(X[b]), Y[b], beta=.02); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): e = np.linalg.norm(net(Xv).cpu().numpy() * 128 - Yv, axis=1); et = np.linalg.norm(net(X).cpu().numpy() * 128 - Yt, axis=1)
        print(f"層 {l:2d} {nm}: 学習外 画素の誤差 中央 {np.median(e):.1f}px 3px 以内 {(e < 3).mean():.2f} 10px 超 {(e > 10).mean():.2f} | 学習 中央 {np.median(et):.1f}px", flush=True)
print("JEVQ_DONE", flush=True)

#!/usr/bin/env python3
"""★ 11/08 全プール(pool_index.jsonl の 43k 本、ローカル)から近距離補正器(near_ref.py)の特徴を作る。ユーザーの指示
   手首だけなのでカメラの摂動は問わない。ラベルは成功軌跡から:
     pick : 指が閉じ始めた手先 − 2cm(先生は物の 2cm 上で掴む)− 今の手先。縁で掴む椀・皿・籠は除く。掴む前・12cm 以内
     place: 指を離した手先 − 8cm(gt_pool と同じ)− 今の手先。持っている間・30cm 以内
   出力は near_ref.py feats と同じ形(W,S,Y,T,E,P,mu)→ near_ref.py train --feats でそのまま学習できる。
   usage: pool_near.py --mode pick --out F.npz --frames 25000 --per 4"""
import argparse, json, re, sys, time, collections
import numpy as np, torch
sys.path.insert(0, "oft_gpu"); from t3lite import _frames, state8
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="pick"); ap.add_argument("--out"); ap.add_argument("--frames", type=int, default=25000); ap.add_argument("--per", type=int, default=4); ap.add_argument("--size", type=int, default=448); ap.add_argument("--pca", type=int, default=32); a = ap.parse_args()
dev = "mps"; G = a.size // 14; rng = np.random.default_rng(0)
RIMS = ("bowl", "plate", "basket", "tray")
rows = [json.loads(l) for l in open("work/t3lite/pool_index.jsonl")]; rows = [r for r in rows if "err" not in r and r.get("i") is not None and r.get("pick")]
if a.mode == "pick": rows = [r for r in rows if not any(k in r["ins"].split(" on ")[0].split(" in ")[0] for k in RIMS)]
else: rows = [r for r in rows if r.get("place") and r.get("j")]
print("候補の試行", len(rows), flush=True)
by = collections.defaultdict(list)
for r in rows: by[r["file"]].append(r)
files = list(by); rng.shuffle(files); tasks = {}
from transformers import AutoModel
m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval(); MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
def enc(x):
    x = torch.as_tensor(np.stack(x), device=dev).permute(0, 3, 1, 2).float() / 255; x = torch.nn.functional.interpolate(x, size=(a.size, a.size), mode="bilinear", align_corners=False); x = (x - MEAN) / STD
    with torch.no_grad(): return m(pixel_values=x).last_hidden_state[:, 1:]
def picks(r, st):   # この試行から使うコマと答え
    e = st[:, :3]
    if a.mode == "pick": tgt = np.asarray(r["pick"]) - [0, 0, .02]; ok = [t for t in range(r["i"]) if np.linalg.norm(tgt - e[t]) < .12]
    else: tgt = np.asarray(r["place"]) - [0, 0, .08]; ok = [t for t in range(r["i"] + 3, r["j"]) if np.linalg.norm(tgt - e[t]) < .30]
    if not ok: return []
    sel = rng.choice(ok, min(a.per, len(ok)), replace=False); return [(int(t), (tgt - e[t]).astype(np.float32)) for t in sel]
N = a.frames; W = np.zeros((N, G, G, a.pca), np.float16); S8 = np.zeros((N, 8), np.float32); Y = np.zeros((N, 3), np.float32); T = np.zeros(N, np.int32); E = np.zeros(N, bool); n = 0; P = mu = None; buf = []; t0 = time.time()
def flush():
    global P, mu
    if not buf: return
    h = np.concatenate([enc([b[1] for b in buf[i:i + 32]]).cpu().numpy() for i in range(0, len(buf), 32)])   # ★ 448px で 256 枚を一度に通すと注意の行列だけで約 6GB → スワップが尽きた
    if P is None:   # PCA は最初のまとまりで
        X = h.reshape(-1, 384)[::5]; mu = X.mean(0); _, _, Vt = np.linalg.svd(X[rng.choice(len(X), min(60000, len(X)), replace=False)] - mu, full_matrices=False); P = Vt[:a.pca].astype(np.float32)
    W[[b[0] for b in buf]] = ((h - mu) @ P.T).reshape(len(buf), G, G, -1).astype(np.float16); buf.clear()
pend = []
for f in files:
    if n >= N: break
    try: z = np.load(f, allow_pickle=True)
    except Exception: continue
    for r in by[f]:
        k = r["ep"]
        if f"state_{k}" not in z.files or f"wrist_{k}" not in z.files: continue
        st = z[f"state_{k}"]; sel = picks(r, st)
        if not sel: continue
        fr = _frames(z[f"wrist_{k}"], [t for t, _ in sel]); tk = re.sub(r"(_\d+)?(__s[\d.]+)?\.npz$", "", r["task"]); ti = tasks.setdefault(tk, len(tasks))
        for t, y in sel:
            if n >= N or t not in fr: continue
            im = fr[t]
            if im.mean() < 12: continue   # ★ Mac が照明の変種を真っ黒に描いたコマ
            buf.append((n, np.ascontiguousarray(im))); S8[n] = state8(st[t, :9]); Y[n] = y; T[n] = ti; E[n] = k % 7 == 3; n += 1
            if len(buf) == 32 and P is not None or len(buf) == 256: flush()
    if n and n % 2000 < a.per * 8: print(n, f"{n/(time.time()-t0+1e-3):.0f} コマ/秒 課題 {len(tasks)}", flush=True)
flush(); W, S8, Y, T, E = W[:n], S8[:n], Y[:n], T[:n], E[:n]
np.savez(a.out, W=W, S=S8, Y=Y, T=T, E=E, P=P, mu=mu); print("POOL_NEAR_DONE", n, "課題", len(tasks), flush=True)

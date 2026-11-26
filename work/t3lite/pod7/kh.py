#!/usr/bin/env python3
"""★ 11/20 種類の頭(Qwen 版): Qwen 自身の答えの `"pick": [` の最後のトークンの隠れ状態 → kd 7 個
   [掴む高さのずれ/0.1m, 本, モカ, 柄, 縁つまみ, 縁の半径/0.05m, 縁の上端/0.1m](work/t3lite/kind_net.py と同じ並び・同じラベルの式)。
   なぜ: 全重ねで DINO の種類の網の値が cs60 の 60 本中 23 本で変わる一方、Qwen の答えた物の名前から作ったラベルは 280/280 で正解と一致(nm.py)。
         名前で分岐する形は使えないので、名前を書いた直後の隠れ状態から学習した頭で読む(什器の頭 fxh と同じ作り)。
   特徴は jev8.py feat の取り置き(tr_qp / ev_*_qp = [N, 2(L14, L18), 1024])。学習の画は正解の答えを教師強制、確かめの画は Qwen 自身の答え(推論時と同じ)。
   usage: python kh.py <j8b の dir> <画の置き場の親(/workspace/p7)> [--layer 1] [--epochs 60] [--out kh.pt]   印 KH_DONE"""
import argparse, json, os, re, sys, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("S"); ap.add_argument("root"); ap.add_argument("--layer", type=int, default=1); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--out", default="kh.pt"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); S = a.S
name_of = lambda o: re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def label(n):   # kind_net.py と同じ
    n = n.lower().replace("_", " "); rv = ((0.040, 0.035) if "white" in n else (0.053, 0.052)) if "bowl" in n else (0.053, 0.052) if "plate" in n else ((0.044, 0.139) if "red" in n else (0.049, 0.103) if "yellow" in n else (0.047, 0.110)) if "mug" in n else None
    return [0.85 if "book" in n else -0.2 if "pudding" in n else 0.7 if "salad" in n else 0.0, float("book" in n), float("moka" in n), float("fry" in n), float(rv is not None), rv[0] / 0.05 if rv else 0.0, rv[1] / 0.1 if rv else 0.0]


obj = lambda ans: (re.search(r'"object"\s*:\s*"([^"]*)"', ans) or [None, ""])[1]
M = json.load(open(f"{S}/tr_meta.json")); X = np.load(f"{S}/tr_qp.npy")[:, a.layer].astype(np.float32); Y = np.array([label(obj(m["ans"])) for m in M], np.float32)
import collections
print("学習", X.shape, "名前の内訳", dict(collections.Counter(obj(m["ans"]) for m in M).most_common(40)), flush=True)
mu = X.mean(0); sd = X.std(0) + 1e-6
tasks = sorted({m["task"] for m in M}); rng = np.random.RandomState(0); ho = set(rng.choice(len(tasks), max(1, len(tasks) // 10), replace=False)); tid = {t: i for i, t in enumerate(tasks)}
va = np.array([tid[m["task"]] in ho for m in M]); print(f"課題 {len(tasks)} 本のうち {len(ho)} 本を取り置き(学習 {int((~va).sum())} 枚・取り置き {int(va.sum())} 枚)", flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 7)).to(dev)
Xt = torch.from_numpy((X - mu) / sd).to(dev); Yt = torch.from_numpy(Y).to(dev); F = torch.nn.functional


def loss(o, y): return F.mse_loss(o[:, 0], y[:, 0]) * 10 + F.binary_cross_entropy_with_logits(o[:, 1:5], y[:, 1:5]) + (F.mse_loss(o[:, 5:], y[:, 5:], reduction="none").sum(1) * y[:, 4]).mean() * 10


def score(o, y, tag):   # 外れ = 旗 4 つのどれかが違う / 掴む高さ 1cm 超 / 縁の半径 5mm 超 / 縁の上端 1cm 超
    o = o.cpu().numpy(); y = y.cpu().numpy(); fl = ((o[:, 1:5] > 0) != (y[:, 1:5] > 0.5)); h = np.abs(o[:, 0] - y[:, 0]) * 10 > 1.0; r = y[:, 4] > 0.5
    rr = (np.abs(o[:, 5] - y[:, 5]) * 5 > 0.5) & r; rz = (np.abs(o[:, 6] - y[:, 6]) * 10 > 1.0) & r; bad = fl.any(1) | h | rr | rz
    print(f"  {tag:14s} {len(y):5d} 枚 外れ {int(bad.sum()):4d}(旗 本{int(fl[:, 0].sum())} モカ{int(fl[:, 1].sum())} 柄{int(fl[:, 2].sum())} 縁{int(fl[:, 3].sum())} / 高さ {int(h.sum())} / 縁の半径 {int(rr.sum())} 上端 {int(rz.sum())})", flush=True); return bad


tr = torch.from_numpy(np.where(~va)[0]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * (len(tr) // 256 + 1))
for ep in range(a.epochs):
    net.train(); p = tr[torch.randperm(len(tr), device=dev)]
    for i in range(0, len(p), 256):
        b = p[i:i + 256]; l = loss(net(Xt[b] + 0.1 * torch.randn_like(Xt[b])), Yt[b]); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    if ep % 10 == 9 or ep == a.epochs - 1:
        net.eval()
        with torch.no_grad(): print(f"周 {ep + 1} loss {float(l):.4f}", flush=True); score(net(Xt[torch.from_numpy(np.where(va)[0]).to(dev)]), Yt[torch.from_numpy(np.where(va)[0]).to(dev)], "取り置きの課題")
net.eval(); print("確かめ(Qwen 自身の答えから。正解のラベルは画の meta の本当の名前):", flush=True)
import glob
for f in sorted(glob.glob(f"{S}/ev_*_meta.json")):
    d = os.path.basename(f)[3:-10]; Me = json.load(open(f)); Xe = np.load(f"{S}/ev_{d}_qp.npy")[:, a.layer].astype(np.float32); Ye = []; nm = 0
    for m in Me:
        z = np.load(f"{a.root}/{m['d']}/{m['f']}", allow_pickle=True); tn = name_of(json.loads(str(z["meta"]))["obj_name"]); Ye.append(label(tn)); nm += label(obj(m["ans"])) != label(tn)
    with torch.no_grad(): bad = score(net(torch.from_numpy((Xe - mu) / sd).to(dev)), torch.tensor(Ye), d)
    print(f"      (Qwen の答えた名前から作ったラベルが違う {nm} 枚)", flush=True)
    for i in np.where(bad)[0][:6]: print("      外れ:", Me[i]["task"][:60], "| 答え", obj(Me[i]["ans"]), flush=True)
torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "layer": [14, 18][a.layer], "d": X.shape[1]}, a.out); print("KH_DONE", a.out)

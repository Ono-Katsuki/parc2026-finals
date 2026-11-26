#!/usr/bin/env python3
"""★ 11/19 頭に「終わり」の出力を足す(動きを出すモデル自身の学習した done 出力で次へ進む)。
   いまの聞き直しは「頭の指が 閉じる(10 step 以上)→ 開く の REQD step 後」という人の書いた規則で発火するので不可(質問 2(a))。
   頭(head_f3、44 次元)の幹は凍らせ、最後の層を 7 → 8 行に広げて 8 行目だけ学ぶ → 動きの 7 出力は元とビット一致。
   正解: 手本の先生の指が 閉じる(10 コマ以上)→ 開く に変わって LAG コマ以降 = 1、それより前 = 0、間のコマは数えない。什器の手本は全部 0。
   usage: done_fit.py --base fxh/head_f3.pt --data D1,D2,… [--fx F1,…] --head out.pt [--lag 20] [--steps 6000] [--every N]   印 DONEFIT_DONE"""
import argparse, re, sys, zlib
from pathlib import Path
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--data"); ap.add_argument("--fx", default=""); ap.add_argument("--head"); ap.add_argument("--lag", type=int, default=20); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--every", type=int, default=1); ap.add_argument("--unfreeze", type=int, default=0); ap.add_argument("--near", type=float, default=0)
a = ap.parse_args(); DEV = "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(0); np.random.seed(0)
H = torch.load(a.base, weights_only=False, map_location="cpu"); D = int(H["d_in"]); h = int(H["hidden"]); assert D == 44 and H["net"]["4.weight"].shape[0] == 7
X, L, EP, VA, TWO = [], [], [], [], []; ne = 0
for dd, fx in [(d, 0) for d in a.data.split(",") if d] + [(d, 1) for d in a.fx.split(",") if d]:
    for p in sorted(Path(dd).glob("*.npz"))[::1 if fx or "c1" in dd or "c2" in dd else a.every]:
        z = np.load(p); x = z["x"].astype(np.float32); g = z["y"][:, 6] > 0
        if x.shape[1] < D: x = np.concatenate([x, np.zeros((len(x), D - x.shape[1]), np.float32)], 1)
        lab = np.zeros(len(x), np.float32)
        if not fx:
            ncl = 0; rel = None
            for t, c in enumerate(g):
                if c: ncl += 1
                elif ncl >= 10 and rel is None: rel = t
            if rel is not None: lab[rel:] = -1; lab[rel + a.lag:] = 1   # −1 = 数えない(離した直後の LAG コマ)
            if a.near and rel is not None: far = np.linalg.norm((x[:, 8:11] - x[:, 11:14])[:, :2], axis=1) > a.near; lab[(lab != 0) & far] = 0   # ★ 離しても物が置き場に無いコマ(落とした・外した)は終わりでない(x の 8:11 = 物−手、11:14 = 置き場−手)
        nm = re.sub(r"_\d+$", "", p.stem); X.append(x); L.append(lab); EP += [ne] * len(x); VA += [zlib.crc32(nm.encode()) % 6 == 0] * len(x); TWO += [("both" in nm or "_and_" in nm) and not fx] * len(x); ne += 1
X = np.concatenate(X); L = np.concatenate(L); EP = np.array(EP); VA = np.array(VA); TWO = np.array(TWO); print(f"試行 {ne} コマ {len(X)} 終わり=1 {(L == 1).mean():.3f} 数えない {(L < 0).mean():.3f} 学習外 {VA.mean():.3f}", flush=True)
T = lambda v: torch.as_tensor(v, device=DEV); mu, sd = T(H["mu"]), T(H["sd"])
net = torch.nn.Sequential(torch.nn.Linear(D, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, 8)); sdict = {k: v.clone() for k, v in H["net"].items()}
sdict["4.weight"] = torch.cat([sdict["4.weight"], torch.zeros(1, h)]); sdict["4.bias"] = torch.cat([sdict["4.bias"], torch.tensor([-3.0])]); net.load_state_dict(sdict); net = net.to(DEV)
W0 = net[4].weight.detach().clone(); B0 = net[4].bias.detach().clone()
ps = list(net[4].parameters()) if not a.unfreeze else list(net.parameters()); opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
Xn = (T(X) - mu) / sd; Lt = T(L); it = np.where(~VA & (L >= 0))[0]; pos = it[L[it] == 1]; neg = it[L[it] == 0]
for s in range(a.steps):
    b = T(np.r_[np.random.choice(pos, 256), np.random.choice(neg, 768)]); out = net(Xn[b] + .02 * torch.randn(len(b), D, device=DEV))[:, 7]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Lt[b]); opt.zero_grad(); loss.backward()
    if not a.unfreeze: net[4].weight.grad[:7] = 0; net[4].bias.grad[:7] = 0
    opt.step(); sch.step()
    if not a.unfreeze:
        with torch.no_grad(): net[4].weight[:7] = W0[:7]; net[4].bias[:7] = B0[:7]   # 重みの減衰で動きの 7 行が動かないよう戻す
    if (s + 1) % 1000 == 0: print(f"  step {s+1} 損失 {loss.item():.4f}", flush=True)
net.eval()
with torch.no_grad(): out = torch.cat([net(Xn[i:i + 65536]) for i in range(0, len(Xn), 65536)]).cpu().numpy()
ref = torch.nn.Sequential(torch.nn.Linear(D, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, 7)); ref.load_state_dict(H["net"]); ref = ref.to(DEV).eval()
with torch.no_grad(): print("動きの 7 出力の差の最大", float((ref(Xn[:65536]) - net(Xn[:65536])[:, :7]).abs().max()), flush=True)
fire = out[:, 7] > 0
for nm, m in (("学習", ~VA), ("学習外", VA)):
    pre = pos_ = late = n2 = e2 = 0; lags = []
    for e in np.unique(EP[m]):
        i = np.where(EP == e)[0]; f = fire[i]; l = L[i]; first = int(np.argmax(f)) if f.any() else None; rel = int(np.argmax(l != 0)) if (l != 0).any() else None
        if first is not None and (rel is None or first < rel): pre += 1   # 離す前に発火(運ぶ途中で聞き直す = 壊れる)
        if rel is not None and (l == 1).any():
            e2 += 1
            if first is not None and first >= rel: pos_ += 1; lags.append(first - rel)
    print(f"{nm}: 試行 {len(np.unique(EP[m]))} 離す前に発火 {pre} | 離した試行 {e2} のうち発火 {pos_} 離してからの step 中央 {np.median(lags) if lags else -1} 90% {np.percentile(lags, 90) if lags else -1} | コマの正解率 0 側 {(~fire[m & (L == 0)]).mean():.4f} 1 側 {fire[m & (L == 1)].mean():.4f}", flush=True)
torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, mu=H["mu"], sd=H["sd"], d_in=D, hidden=h, done=1), a.head); print("DONEFIT_DONE", flush=True)

#!/usr/bin/env python3
"""★ 11/20 頭に「終わり」の出力を足す・正解は sim の本当の状態から(done_fit.py の先生の指の版は離す前に発火した)。
   手本 = done_col.sh の XDUMP(x・y・g)。g = コマごとの [物と置き先の水平距離, 高さの差, 手先と物の距離, 指の開き, 聞き直しの回数, 成功]。
   正解: 聞き直しの回数が同じ区間ごとに、「物が置き先から NEAR 以内」かつ「手先と物の距離 > その区間の最小 + AWAY」(= 置いて手を離した)コマ = 1。
         1 になり始めの LAG コマは数えない。物や置き先が無い課題(什器、g の距離 9)は全部 0。
   形: --mode row = 頭の最後の層を 7 → 8 行に広げて 8 行目だけ学ぶ(幹は凍結・動きの 7 出力はビット一致)。
       --mode br  = 同じ入力から別の小さな枝(44 → 64 → 64 → 1)。動きの網は触らない。保存は net(7 行のまま)+ dnet。
   学習外 = 課題名の crc32 % 5 == 0。 usage: done_fit2.py --base head_f3.pt --data D1,D2,… --head out.pt [--mode row|br] [--steps 6000]   印 DONEFIT2_DONE"""
import argparse, re, zlib
from pathlib import Path
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--data"); ap.add_argument("--head"); ap.add_argument("--mode", default="row"); ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--near", type=float, default=.06); ap.add_argument("--away", type=float, default=.03); ap.add_argument("--lag", type=int, default=4); ap.add_argument("--all", type=int, default=0)
a = ap.parse_args(); DEV = "cpu"; torch.manual_seed(0); np.random.seed(0)
H = torch.load(a.base, weights_only=False, map_location="cpu"); D = int(H["d_in"]); h = int(H["hidden"]); assert D == 44 and H["net"]["4.weight"].shape[0] == 7
def label(g):
    lab = np.zeros(len(g), np.float32)
    for q in np.unique(g[:, 4]):
        i = np.where(g[:, 4] == q)[0]; d = g[i, 2]; on = (g[i, 0] < a.near) & (d > d.min() + a.away) & (np.arange(len(i)) > int(np.argmin(d)))
        if g[i[0], 0] < a.near and q > 0: lab[i] = 1; continue   # 聞き直した時点でもう置いてある(残りが無い)区間は最初から終わり
        if on.any():
            k = int(np.argmax(on)); lab[i[k:]] = np.where(on[k:], 1, 0); lab[i[k:k + a.lag]] = -1
    return lab
X, L, EP, VA, G = [], [], [], [], []; ne = 0; seen = set()
for dd in a.data.split(","):
    for p in sorted(Path(dd).glob("*.npz")):
        if p.name in seen: continue
        seen.add(p.name); z = np.load(p); x = z["x"].astype(np.float32); g = z["g"]; n = min(len(x), len(g)); x, g = x[:n], g[:n]
        if x.shape[1] < D: x = np.concatenate([x, np.zeros((n, D - x.shape[1]), np.float32)], 1)
        nm = re.sub(r"_\d+$", "", p.stem); X.append(x); L.append(label(g)); G.append(g); EP += [ne] * n; VA += [(zlib.crc32(nm.encode()) % 5 == 0) and not a.all] * n; ne += 1
X = np.concatenate(X); L = np.concatenate(L); G = np.concatenate(G); EP = np.array(EP); VA = np.array(VA)
print(f"試行 {ne} コマ {len(X)} 終わり=1 {(L == 1).mean():.3f} 数えない {(L < 0).mean():.3f} 学習外のコマ {VA.mean():.3f}", flush=True)
T = lambda v: torch.as_tensor(v, device=DEV); mu, sd = T(H["mu"]), T(H["sd"]); Xn = (T(X) - mu) / sd; Lt = T(L)
mk = lambda o: torch.nn.Sequential(torch.nn.Linear(D, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, o))
ref = mk(7); ref.load_state_dict(H["net"]); ref.eval()
if a.mode == "row":
    net = mk(8); sd_ = {k: v.clone() for k, v in H["net"].items()}; sd_["4.weight"] = torch.cat([sd_["4.weight"], torch.zeros(1, h)]); sd_["4.bias"] = torch.cat([sd_["4.bias"], torch.tensor([-3.0])]); net.load_state_dict(sd_)
    W0 = net[4].weight.detach().clone(); B0 = net[4].bias.detach().clone(); ps = list(net[4].parameters()); f = lambda v: net(v)[:, 7]
elif a.mode == "br1":   # ★ 幹の 1 層目(凍結)を動きの網と共有し、その先に「終わり」の枝(h → 64 → 1)。1 つの網に出力の枝が 2 本ある形
    dnet = torch.nn.Sequential(torch.nn.Linear(h, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); ps = list(dnet.parameters())
    def f(v):
        with torch.no_grad(): u = ref[1](ref[0](v))
        return dnet(u)[:, 0]
else:
    dnet = torch.nn.Sequential(torch.nn.Linear(D, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); ps = list(dnet.parameters()); f = lambda v: dnet(v)[:, 0]
opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
it = np.where(~VA & (L >= 0))[0]; pos = it[L[it] == 1]; neg = it[L[it] == 0]
for s in range(a.steps):
    b = T(np.r_[np.random.choice(pos, 256), np.random.choice(neg, 768)]); out = f(Xn[b] + .02 * torch.randn(len(b), D))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Lt[b]); opt.zero_grad(); loss.backward()
    if a.mode == "row": net[4].weight.grad[:7] = 0; net[4].bias.grad[:7] = 0
    opt.step(); sch.step()
    if a.mode == "row":
        with torch.no_grad(): net[4].weight[:7] = W0[:7]; net[4].bias[:7] = B0[:7]
    if (s + 1) % 2000 == 0: print(f"  step {s+1} 損失 {loss.item():.4f}", flush=True)
with torch.no_grad():
    out = f(Xn).numpy()
    if a.mode == "row": print("動きの 7 出力の差の最大", float((ref(Xn[:65536]) - net(Xn[:65536])[:, :7]).abs().max()), flush=True)
fire = out > 0
for nm, m in (("学習", ~VA), ("学習外", VA)):
    if not m.any(): continue
    ne_ = pre = pre8 = hit = miss = 0; lags = []
    for e in np.unique(EP[m]):   # 区間(聞き直しの回数)ごとに: 正解が 1 になる前の立ち上がり = 早すぎ、1 になってからの最初の発火までの step
        i = np.where(EP == e)[0]
        for q in np.unique(G[i, 4]):
            j = i[G[i, 4] == q]; l = L[j]; fr = fire[j]; ne_ += 1
            if (l != 0).any():
                k = int(np.argmax(l != 0)); pre += bool(fr[:k].any()); pre8 += bool(fr[:max(0, k - 8)].any())
                if fr[k:].any(): hit += 1; lags.append(int(np.argmax(fr[k:])))
                else: miss += 1
            else: pre += bool(fr.any()); pre8 += bool(fr.any())
    print(f"{nm}: 区間 {ne_} 早すぎる発火 {pre}(8 コマより前 {pre8})| 終わりのある区間 {hit + miss} のうち発火 {hit}(遅れの中央 {np.median(lags) if lags else -1}・90% {np.percentile(lags, 90) if lags else -1})| コマの正解率 0 側 {(~fire[m & (L == 0)]).mean():.4f} 1 側 {fire[m & (L == 1)].mean():.4f}", flush=True)
sv = dict(net={k: v for k, v in (net if a.mode == "row" else ref).state_dict().items()}, mu=H["mu"], sd=H["sd"], d_in=D, hidden=h, done=a.mode)
if a.mode != "row": sv["dnet"] = dnet.state_dict()
torch.save(sv, a.head); print("DONEFIT2_DONE", flush=True)

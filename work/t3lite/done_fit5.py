#!/usr/bin/env python3
"""★ 11/20 「終わり」の枝の学習し直し その 2(done_fit4 の続き)。本物の摂動つきの記録(xl_join.py: xl_c951・xl_u951)に当てると、
   fit3 の枝は 60 本で早すぎ 12(閉じる 0 回 1・閉じている最中 5)、x を崩して学習した fit4 でも 19(0・6)= 机上の崩しでは「運んでいる最中に立つ」が直らない。
   直し 2 つ(どちらも学習。人の書いた条件は入れない):
     (1) 門: 終わり = min( f([頭の 1 層目の特徴, 履歴 2]) , g(履歴 2) )。g は自分の指の指令の履歴だけを見る小さな網で、同じ正解から一緒に学習する。
         頭の入力 x がどれだけ学習の外へ飛んでも、出力は g を超えない(g は 2 次元なので全域を表で確かめられる)。
     (2) 本物の摂動つきの記録を負例・正例として学習に混ぜる(MIX=置き場の名前をカンマ区切り)。
   正解は done_cv.label のまま。ただし正解 1 のコマのうち「最後の閉じるから 5 step 未満」(離した後に指がちらついたコマ)は数えない(−1)。
   学習外: 課題名の 5 分割。摂動なしの手本・xl_c951・xl_u951 をそれぞれ、その分割の課題だけで採点して合計する。
   usage: done_fit5.py <元の頭 head.pt> <出力 head_d.pt> [steps=6000]   env: GATE(既定 1)・MIX(既定 xl_u951)・AUGS(.35)・AUGN(.25)・TEST(既定 xl_c951,xl_u951)   印 DONEFIT5_DONE"""
import os, sys, zlib, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import done_cv as D
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2); F = torch.nn.functional
K = torch.load(sys.argv[1], weights_only=False, map_location="cpu"); h = int(K["hidden"]); di = int(K["d_in"]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
GATE = int(os.environ.get("GATE", 1)); MIX = [d for d in os.environ.get("MIX", "xl_u951").split(",") if d]; TEST = [d for d in os.environ.get("TEST", "xl_c951,xl_u951").split(",") if d]
AUGS = float(os.environ.get("AUGS", .35)); AUGN = float(os.environ.get("AUGN", .25))
l1 = torch.nn.Linear(di, h); l1.load_state_dict({"weight": K["net"]["0.weight"], "bias": K["net"]["0.bias"]})
for p in l1.parameters(): p.requires_grad_(False)
SETS = {}
def prep(name, dirs):
    X, L, G, Hh, EP, NM = D.load(dirs); L = L.copy(); L[(L == 1) & (Hh[:, 1] * 40 < 5)] = -1
    Xn = (torch.tensor(np.c_[X, np.zeros((len(X), di - X.shape[1]), np.float32)]) - torch.as_tensor(K["mu"]).float()) / torch.as_tensor(K["sd"]).float()
    SETS[name] = dict(Xn=Xn, L=L, G=G, Hh=Hh, EP=EP, NM=NM, Ht=torch.tensor(Hh))
prep("手本", ("dc_off", "dc_3", "dc_tr"))
for d in sorted(set(MIX + TEST)): prep(d, (d,))
TR = ["手本"] + MIX; cat = lambda k: torch.cat([SETS[n][k] for n in TR]) if k in ("Xn", "Ht") else np.concatenate([SETS[n][k] for n in TR])
Xn, Ht, L, NM = cat("Xn"), cat("Ht"), cat("L"), cat("NM"); Lt = torch.tensor(L); SRC = np.concatenate([[i] * len(SETS[n]["L"]) for i, n in enumerate(TR)])
print("学習の置き場", TR, "コマ", len(L), "正解 1", int((L == 1).sum()), "数えない", int((L < 0).sum()), "| 門", GATE, flush=True)
class DN(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.f = torch.nn.Sequential(torch.nn.Linear(h + 2, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); s.g = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.GELU(), torch.nn.Linear(16, 1)) if GATE else None
    def forward(s, xn, hh, drop=0.0):
        z = F.gelu(l1(xn)); a = s.f(torch.cat([F.dropout(z, drop, s.training), hh], 1))[:, 0]
        if s.g is None: return a, a, a
        b = s.g(hh)[:, 0]; return torch.minimum(a, b), a, b
def fit(it):
    net = DN(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); net.train()
    pos = it[L[it] == 1]; negs = [it[(L[it] == 0) & (SRC[it] == i)] for i in range(len(TR))]; negs = [n for n in negs if len(n)]
    for s in range(steps):
        b = np.r_[np.random.choice(pos, 256), np.concatenate([np.random.choice(n, 768 // len(negs)) for n in negs])]; xb = Xn[b].clone(); u = torch.rand(len(b))
        sh = u < AUGS; xb[sh] = Xn[np.random.choice(it, int(sh.sum()))]
        nz = (u >= AUGS) & (u < AUGS + AUGN); xb[nz] += torch.randn(int(nz.sum()), di) * (0.2 + 0.8 * torch.rand(int(nz.sum()), 1))
        o, a, g = net(xb, Ht[b], .2); loss = F.binary_cross_entropy_with_logits(o, Lt[b])
        if GATE: loss = loss + .5 * F.binary_cross_entropy_with_logits(g, Lt[b])   # 門も単独で同じ正解を学ぶ(min の片側だけに勾配が偏らないように)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net
def score(net, name, va):
    S_ = SETS[name]
    with torch.no_grad(): o = net(S_["Xn"], S_["Ht"])[0].numpy()
    f = o > 0; r = list(D.score(f, S_["L"], S_["G"], S_["EP"], va)); kinds = [0, 0, 0]
    for e in np.unique(S_["EP"][va]):
        i = np.where(S_["EP"] == e)[0]
        for q in np.unique(S_["G"][i, 4]):
            j = i[S_["G"][i, 4] == q]; l = S_["L"][j]; fr = f[j]
            if (l == -1).all(): continue
            k = max(0, int(np.argmax(l != 0)) - 8) if (l != 0).any() else len(j)
            if fr[:k].any(): t = j[int(np.argmax(fr[:k]))]; kinds[0 if S_["Hh"][t, 0] == 0 else 1 if S_["Hh"][t, 1] == 0 else 2] += 1
    return np.array(r[:4] + kinds, float)
NAMES = ["手本"] + TEST; res = {n: np.zeros(7) for n in NAMES}
for fold in range(5):
    inf = lambda nm: np.array([zlib.crc32(n.encode()) % 5 == fold for n in nm]); net = fit(np.where(~inf(NM) & (L >= 0))[0])
    for n in NAMES: res[n] += score(net, n, inf(SETS[n]["NM"]))
for n in NAMES:
    r = res[n]; print("学習外 5 分割 [%s]: 区間 %d 早すぎ %d(閉じる 0 回 %d・閉じている最中 %d・その他 %d)| 終わり %d 中 15 コマ以内に発火 %d" % (n, r[0], r[1], r[4], r[5], r[6], r[2], r[3]), flush=True)
net = fit(np.where(L >= 0)[0])
if GATE:
    with torch.no_grad(): T = net.g(torch.tensor([[a / 50, b / 40] for a in range(51) for b in range(41)], dtype=torch.float32))[:, 0].numpy().reshape(51, 41) > 0
    print("門の表(全部で学習): 立つマス %d/2091・閉じる 0 回の行 %d・最後の閉じるから 0 step の列 %d | 立つ行(閉じるの累計)の最小 %s・立つ列(最後の閉じるから)の最小 %s" % (T.sum(), T[0].sum(), T[:, 0].sum(), np.where(T.any(1))[0].min() if T.any() else None, np.where(T.any(0))[0].min() if T.any() else None))
K2 = dict(K); K2["dnet"] = net.f.state_dict(); K2["done"] = "l1+hist2 mix %s gate %d" % (",".join(MIX), GATE)
if GATE: K2["dgate"] = net.g.state_dict()
torch.save(K2, sys.argv[2]); print("DONEFIT5_DONE", sys.argv[2])

"""10/11 GROOVE 簡易版の設定を sim なしで絞る。R1(K=8)の実行済み行動 = 8 個ずつのチャンクの連結なので、
提出サーバと同じ _groove を順に掛け直し、行動の 2 階差(手先の jerk の代理)と元の計画からの累積のずれを測る。
参照: 平均化(te1)で実際に送った行動の 2 階差。"""
import numpy as np, json, glob, os, sys, itertools
os.chdir(os.path.expanduser("~/dev/PARC2026_pre"))
def groove(r, hist, last_g, mu, eps, gw=100.0, H=8):
    h2 = hist[0] if hist[0] is not None else (hist[1] if hist[1] is not None else r[0, :6])
    h1 = hist[1] if hist[1] is not None else r[0, :6]
    g = r[:, 6]; w = np.full(H, mu); pg = g[0] if last_g is None else last_g
    for t in range(H):
        gp = pg if t == 0 else g[t - 1]
        if np.sign(g[t]) != np.sign(gp): w[max(0, t - 5):t + 6] = mu * gw
    D = np.zeros((H, H)); c = np.zeros((H, 6))
    for t in range(H):
        D[t, t] = 1.0
        if t >= 1: D[t, t - 1] = -2.0
        if t >= 2: D[t, t - 2] = 1.0
    c[0] = 2 * h1 - h2; c[1] = -h1
    S = np.tril(np.ones((H, H))); A = D.T @ D + S.T @ np.diag(w) @ S
    v = np.linalg.solve(A, D.T @ c + S.T @ np.diag(w) @ S @ r[:, :6])
    dev = np.abs(np.cumsum(v - r[:, :6], axis=0)).max()
    if dev > eps: v = r[:, :6] + (v - r[:, :6]) * (eps / dev)
    out = r.copy(); out[:, :6] = v; return out, g[-1]
def episodes(names):
    for n in names:
        for f in glob.glob(f"work/eval_te_{n}/*.npz"):
            z = np.load(f, allow_pickle=True); yield z["action_0"].astype(np.float64)
def d2(a, sl=slice(0, 3)):  # 並進 3 次元の 2 階差のノルム
    return np.linalg.norm(np.diff(a[:, sl], 2, axis=0), axis=1)
base = list(episodes(["base", "bbase", "t2base", "t2bbase"]))
te = list(episodes(["te1", "bte1", "t2te1", "t2bte1"]))
def stats(eps_list):
    x = np.concatenate([d2(a) for a in eps_list]); r = np.concatenate([d2(a, slice(3, 6)) for a in eps_list])
    return x.mean(), np.sqrt((x ** 2).mean()), r.mean()
print("R1 そのまま   並進 2 階差 平均 %.4f rms %.4f / 回転 %.4f" % stats(base))
print("平均化(te1)   並進 2 階差 平均 %.4f rms %.4f / 回転 %.4f" % stats(te))
rows = []
for mu, eps in itertools.product([1.0, 0.3, 0.1, 0.03, 0.01], [0.15, 0.3, 0.5, 1.0]):
    outs = []; devs = []
    for a in base:
        hist = [None, None]; lg = None; o = []
        for k in range(0, len(a), 8):
            r = a[k:k + 8]
            if len(r) < 8: o.append(r); break
            v, lg = groove(r, hist, lg, mu, eps)
            devs.append(np.abs(np.cumsum(v[:, :6] - r[:, :6], axis=0)[:, :3]).max())
            o.append(v); hist = [v[-2, :6], v[-1, :6]]
        outs.append(np.concatenate(o))
    m, rm, rr = stats(outs)
    rows.append((mu, eps, m, rm, rr, np.median(devs), np.percentile(devs, 95)))
    print(f"GROOVE μ={mu:<5} ε={eps:<4}  並進 平均 {m:.4f} rms {rm:.4f} / 回転 {rr:.4f} | 累積ずれ(並進) 中央 {np.median(devs):.3f} 95% {np.percentile(devs,95):.3f}")

"""★ 11/20 並進の指令の後処理を替えたら「指令の 2 階差分」がどれだけ減るかを、取ってある軌跡から開ループで見積もる(滑らかさの段。通しの対の前の当たり付け)。
usage: smq_filt.py <軌跡の置き場> [--all](既定は成功した本だけ)
やり方: 軌跡の act(方策が返した並進 = 指数平均 0.3 の後)から、頭の生の出力を y_t = (a_t − 0.7 a_{t−1}) / 0.3 で戻す(t=0 は a_0 そのもの)。
        その y に別の後処理を掛け直し、指令の 2 階差分のノルム(= 手先の位置の 3 階差分に当たる量)の和と、遅れ(指令の 1 階の重心のずれ)を区間ごとに比べる。
        ★ 開ループの見積もり: 後処理を替えると手の動きが変わり、次の頭の出力も変わる。成否と本当の jerk は通しの対でしか決まらない。
区間は smq_where.py と同じ(出だし 10 step / 指の切り替えの −6〜+12 step / 終わり 10 step / 移動)。"""
import numpy as np, json, glob, sys
D = sys.argv[1]; ALL = "--all" in sys.argv; NM = ["出だし", "指の前後", "終わり", "移動"]
def ema(y, a, zero=False):
    o = np.zeros_like(y); p = np.zeros(3) if zero else None
    for t in range(len(y)): p = y[t].copy() if p is None else a * y[t] + (1 - a) * p; o[t] = p
    return o
def slew(x, s):
    o = np.zeros_like(x); po = np.zeros(3)
    for t in range(len(x)):
        lim = np.clip(x[t], po - s, po + s); po = np.where(np.abs(x[t]) <= np.abs(po), x[t], lim); o[t] = po
    return o
F = {"今(0.3)": lambda y: ema(y, .3), "0.3・0 始まり": lambda y: ema(y, .3, True), "0.2": lambda y: ema(y, .2), "2 段 0.46": lambda y: ema(ema(y, .46), .46),
     "2 段 0.55": lambda y: ema(ema(y, .55), .55), "上限 .15": lambda y: slew(ema(y, .3), .15), "上限 .10": lambda y: slew(ema(y, .3), .10),
     "2 段 0.46 + 上限 .15": lambda y: slew(ema(ema(y, .46), .46), .15), "2 段 0.55 + 上限 .15": lambda y: slew(ema(ema(y, .55), .55), .15)}
S = {k: np.zeros((4, 2)) for k in F}; lag = {k: [] for k in F}; n_ep = 0; hjc = []
for f in sorted(glob.glob(D + "/*.npz")):
    z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; n = len(T)
    if (not ALL and not (m["done"] and not m["collided"])) or n < 40: continue
    p, act = T[:, :3], T[:, 14:21]; a = act[:, :3].astype(np.float64)
    y = np.zeros_like(a); y[0] = a[0]; y[1:] = (a[1:] - .7 * a[:-1]) / .3
    g = act[:, 6]; sw = [i for i in range(1, n) if g[i] != g[i - 1]]
    seg = np.full(n, 3); seg[:10] = 0; seg[-10:] = 2
    for s in sw: seg[max(0, s - 6):s + 12] = 1
    hj = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1)   # 長さ n-3(t の位置の 3 階差分)
    d2a = np.linalg.norm(np.diff(np.r_[np.zeros((2, 3)), a], 2, axis=0), axis=1)   # 長さ n(t の指令の 2 階差分。t=0 の前は 0)
    if n > 12: hjc.append(np.corrcoef(hj, d2a[: n - 3])[0, 1])
    for k, fn in F.items():
        o = fn(y); d2 = np.linalg.norm(np.diff(np.r_[np.zeros((2, 3)), o], 2, axis=0), axis=1)
        for q in range(4): S[k][q] += (d2[seg == q].sum(), (seg == q).sum())
        lag[k].append(np.abs(np.cumsum(o, 0) - np.cumsum(a, 0)).max())   # 今の指令の積分(= 進んだ量の見当)との最大のずれ(指令の単位 × step)
    n_ep += 1
print(f"{D}: {n_ep} 本({'全部' if ALL else '成功だけ'})  手先 jerk と指令の 2 階差分の相関(本ごとの中央){np.median(hjc):.2f}")
b = S["今(0.3)"][:, 0]
print("後処理                    指令の 2 階差分の和(今 = 1.00): 全体  " + "  ".join(NM) + "   積分の最大のずれ 中央(指令 × step)")
for k in F:
    s = S[k][:, 0]; print(f"{k:22s}  {s.sum() / b.sum():5.2f}   " + "   ".join(f"{s[q] / b[q]:5.2f}" for q in range(4)) + f"      {np.median(lag[k]):5.2f}")
print("区間ごとの「今」の割合: " + "  ".join(f"{NM[q]} {b[q] / b.sum():.1%}(1 step あたり {b[q] / S['今(0.3)'][q, 1]:.3f})" for q in range(4)))

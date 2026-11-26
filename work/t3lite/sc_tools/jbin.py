import numpy as np, json, glob, sys
D = sys.argv[1]
H = []; C = []; SEG = []; LG = {k: [] for k in range(-1, 5)}
for f in sorted(glob.glob(D + "/*.npz")):
    z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; n = len(T)
    if not (m["done"] and not m["collided"]) or n < 40: continue
    p, act = T[:, :3], T[:, 14:21]; a = act[:, :3].astype(np.float64)
    hj = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1)                    # hj[i] は p[i..i+3] を使う
    d2 = np.linalg.norm(np.diff(np.r_[np.zeros((2, 3)), a], 2, axis=0), axis=1)        # d2[t] は a[t-2..t]
    g = act[:, 6]; sw = [i for i in range(1, n) if g[i] != g[i - 1]]
    seg = np.full(n, 3); seg[:10] = 0; seg[-10:] = 2
    for s in sw: seg[max(0, s - 6):s + 12] = 1
    # 窓: 位置 p[i..i+3] に効く指令は a[i-?..i+2] あたり。直近 5 step の指令の 2 階差分の最大で束ねる
    w = np.array([d2[max(0, i - 2):i + 3].max() for i in range(n - 3)])
    H.append(hj); C.append(w); SEG.append(seg[: n - 3])
    for k in LG:
        x = d2[max(0, k):n - 3 + k] if k >= 0 else d2[: n - 3 + k]; y = hj[: len(x)] if k >= 0 else hj[-k:]
        if k >= 0: y = hj[: len(x)]
        LG[k].append(np.corrcoef(x[: len(y)], y[: len(x)])[0, 1])
H = np.concatenate(H); C = np.concatenate(C); SEG = np.concatenate(SEG)
print(D, "step", len(H), "手先 jerk 平均", round(H.mean(), 2))
print("ずれ(指令が何 step 先か)ごとの相関の中央:", {k: round(float(np.median(v)), 2) for k, v in LG.items()})
ed = [0, .005, .01, .02, .04, .08, .16, 9]
for nm, q in (("全部", np.ones(len(H), bool)), ("移動", SEG == 3), ("指の前後", SEG == 1)):
    print(nm, "直近 5 step の指令の 2 階差分の最大で束ねた: 幅 / step の割合 / 手先 jerk の平均 / jerk の和の割合")
    for lo, hi in zip(ed[:-1], ed[1:]):
        s = q & (C >= lo) & (C < hi)
        if s.sum(): print(f"   {lo:5.3f}〜{hi:5.3f}  {s.sum() / q.sum():6.1%}  {H[s].mean():6.2f}  {H[s].sum() / H[q].sum():6.1%}")

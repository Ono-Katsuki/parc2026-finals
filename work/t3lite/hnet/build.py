#!/usr/bin/env python3
"""★ 11/24 「持っている」を学習で読む網(hnet)の材料。再生記録 rp_*.jsonl(step ごとの物の本当の位置 op・指 g2)+ 軌跡 _tj(手先・行動)+ サーバの記録 dbg(手書きの held・lf)を並べる。
   usage: build.py stats | build.py make <out.npz>"""
import json, sys, os, glob, numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"
def sets():
    for f in sorted(glob.glob(P + "rp_*.jsonl")):
        b = os.path.basename(f)[3:-6]; parts = b.split("_"); v = "_".join(parts[:-2]); sk = "_".join(parts[-2:]); s = parts[-2]
        if os.path.isdir(P + f"rq_{v}_{s}_tj") and os.path.exists(P + f"rq_{v}_{sk}.dbg.jsonl") and os.path.exists(P + f"rq_{v}_{sk}.json"): yield v, sk, s, f
def dbg_eps(v, sk):
    eps, cur, pt = [], [], 10 ** 9
    for l in open(P + f"rq_{v}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    return eps
def episodes():
    for v, sk, s, f in sets():
        J = json.load(open(P + f"rq_{v}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps"))
        R = {(r["task"], int(r["ep"])): r for r in map(json.loads, open(f))}; D = dbg_eps(v, sk)
        if len(D) != len(J): print("★ dbg と json の本数違い", v, sk, len(D), len(J), file=sys.stderr); continue
        for j, E in zip(J, D):
            r = R.get((j["task"], int(j["ep"]))); tj = P + f"rq_{v}_{s}_tj/{j['task']}_ep{j['ep']}.npz"
            if r is None or not os.path.exists(tj): continue
            if "g2" not in r or "op" not in r: continue
            X = np.load(tj)["traj"]; op = np.array(r["op"]); g2 = np.array(r["g2"])
            if not (len(op) == len(g2) == len(X)): continue
            yield v, sk, j, E, X, op, g2
if sys.argv[1] == "stats":
    n = 0; dl = []; da = []; off = []
    for v, sk, j, E, X, op, g2 in episodes():
        n += 1; d = np.linalg.norm(op - X[:, :3], axis=1); lift = op[:, 2] - op[0, 2]; gap = g2[:, 0] - g2[:, 1]
        dl += list(d[lift > .03]); da += list(d)
        if n <= 3:   # 並びの確かめ: dbg の t と w を rp の gw と比べる
            gw = np.array(r_ := [x for x in g2[:, 0]]); W = {e["t"]: e["w"] for e in E}
            for k in (0, 1, -1): off.append([round(float(np.mean([abs(W[t] - gw[t + k]) for t in W if 0 <= t + k < len(gw)])), 5) for _ in [0]][0])
    print("本数", n, "| 上がっている step の 物−手 の距離 分位 50/90/99/99.9:", np.round(np.percentile(dl, [50, 90, 99, 99.9]) * 100, 1), "cm | 全 step 中央", round(float(np.median(da)) * 100, 1))
    print("dbg の w と rp の指の差(ずれ 0/+1/−1・先頭 3 本):", off)
K = 8
def label(X, op, g2):
    """本当の物の位置から「今の指の中に物がある」を作る(学習のラベルだけ。サーバは使わない)。1 / 0 / −1(どちらとも言えない = 学習から外す)"""
    n = len(X); cmd = X[:, 20]; gap = g2[:, 0] - g2[:, 1]; ez = X[:, 2]; oz = op[:, 2]; off = op - X[:, :3]; y = np.zeros(n, np.int8)
    if os.environ.get("HN_HAND"):   # ★ v2: 物−手 の差を手の座標で(柄を掴んだフライパンは手と一緒に回るので、世界の座標の差は 3cm を超える)
        from scipy.spatial.transform import Rotation as Rt
        off = Rt.from_quat(X[:, 3:7]).inv().apply(off)
    i = 0
    while i < n:
        if cmd[i] <= 0: i += 1; continue
        j = i
        while j < n and cmd[j] > 0: j += 1          # 閉じの指令が続く区間 [i, j)
        for t in range(i, j):
            st = t > i and abs(gap[t] - gap[t - 1]) < 5e-4 and gap[t] > .003
            if not st: continue                       # 指が動いている・閉じ切った = 0
            up = [u for u in range(t, j) if ez[u] - ez[t] > .02]
            if not up: y[t] = -1; continue            # 手が上がらないまま = どちらとも言えない
            u = up[0]; y[t] = 1 if (oz[u] - oz[t] > .01 and np.linalg.norm(off[u] - off[t]) < .02) else 0
        # 運ぶ間: 区間の中で初めて「持って上がった」step t* のあとは、物と手の差が t* のときから 3cm 以内のあいだ 1(落としたら 0)
        ts = [t for t in range(i, j) if y[t] == 1]
        if ts:
            t0 = ts[0]
            for t in range(t0, j): y[t] = 1 if np.linalg.norm(off[t] - off[t0]) < .03 else 0
        # 離す側: 区間の終わりに持っていたなら、指が 1.5mm 開くまで 1
        if j < n and y[j - 1] == 1:
            g0 = gap[j - 1]; t = j
            while t < n and gap[t] - g0 < .0015: y[t] = 1; t += 1
        i = j
    return y
XY = None
def feats(g2, cmd, ez, lf, t):
    f = []
    for k in range(K):
        a = max(t - k, 0); b = max(t - 1 - k, -1)
        f += [g2[a, 0] - g2[a, 1], g2[a, 0], g2[a, 1], (cmd[b] if b >= 0 else -1.0), ez[a] - ez[t]]
        if XY is not None: f += [XY[a, 0] - XY[t, 0], XY[a, 1] - XY[t, 1]]   # ★ v4: 手の水平の動き(柄を置いて指が滑る・手が止まるを読む)
    f += [np.clip(lf / 10.0, -2, 2), float(lf > 0)]
    return f
if sys.argv[1] == "make":
    F, Y, H, G = [], [], [], []; gi = 0; keys = []
    for v, sk, j, E, X, op, g2 in episodes():
        y = label(X, op, g2); W = {e["t"]: e for e in E}; cmd = X[:, 20]; ez = X[:, 2]
        XY = X[:, :2] if os.environ.get("HN_XY") else None
        yf = y.copy().astype(float); last = 0.0
        for i in range(len(yf)):   # どちらとも言えない step は直前の正解で埋める(直前の判定の入力用)
            if yf[i] < 0: yf[i] = last
            last = yf[i]
        for i in range(len(X)):
            e = W.get(i + 1)
            if e is None or y[i] < 0: continue
            f_ = feats(g2, cmd, ez, float(e["lf"]), i)
            if os.environ.get("HN_PREV"): f_ = f_ + [yf[i - 1] if i > 0 else 0.0]   # ★ v3: 直前の step の自分の判定(学習では正解、サーバでは網自身の直前の出力)
            F.append(f_); Y.append(int(y[i])); H.append(int(bool(e["held"]))); G.append(gi)
        keys.append(f"{v}|{sk}|{j['task']}|{j['ep']}"); gi += 1
    F = np.array(F, np.float32); Y = np.array(Y); H = np.array(H); G = np.array(G)
    np.savez(sys.argv[2], F=F, Y=Y, H=H, G=G, keys=np.array(keys))
    print("本数", gi, "step", len(Y), "正例", int(Y.sum()), "| 手書きの held と本当の一致", round(float((H == Y).mean()), 4), "| 手書き held=1 のうち本当 1", round(float(Y[H == 1].mean()), 3), "| 本当 1 のうち手書き 1", round(float(H[Y == 1].mean()), 3))

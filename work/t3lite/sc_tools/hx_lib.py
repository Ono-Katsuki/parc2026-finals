#!/usr/bin/env python3
"""頭の入力を記録(T3_DBG の dbg.jsonl + 軌跡 npz)から組み直す(11/23・sim もサーバも回さない。頭の小さな MLP だけ cpu で読む)。
   組み直せない値: 縁の寸法 bow(2 値・回ごとに一定)→ 記録の指の出力 g に合うように当てはめる。ZL は探針の dd から(回の中で一定)。
   検算: 組み直した入力での頭の出力と、記録の g(生の y[6])の差。"""
import json, math, glob, os
import numpy as np, torch
from torch import nn
R = "/Users/USER/dev/PARC2026_pre/"; P = R + "work/t3lite/fxh/"
def head():
    K = torch.load(R + "work/t3lite/fxh/head_d5D.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])
    H = nn.Sequential(nn.Linear(int(K["d_in"]), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7)).eval(); H.load_state_dict(K["net"])
    return H, torch.as_tensor(K["mu"]).float(), torch.as_tensor(K["sd"]).float(), int(K["d_in"])
def eps(ver, sk):
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps")); E = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: E.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: E.append(cur)
    return list(zip(J, E))
def aa(q):
    w = float(np.clip(q[3], -1, 1)); den = math.sqrt(max(1 - w * w, 0)); return np.zeros(3) if den < 1e-8 else np.asarray(q[:3]) * 2 * math.acos(w) / den
NAMES = [("向き", slice(3, 6)), ("指の状態", slice(6, 8)), ("物−手 水平", [8, 9, 14, 15, 20, 21]), ("物−手 高さ", [10, 16, 22]), ("置き場−手 水平", [11, 12, 17, 18]), ("置き場−手 高さ", [13, 19]),
         ("最初の物の見当−手", slice(23, 26)), ("最初の置き場の見当−手", slice(26, 29)), ("ZL−手", [29]), ("浮き lf", [30]), ("指の幅", [31, 32]), ("指の速さ dw", [33]), ("上下の速さ dz", [34]), ("縁 bow", [35, 36]), ("opn・静止・held", [37, 38, 39])]
def build(ver, sk, j, E, hd=44):
    """1 回分の入力の列 X(N×hd)・記録の g・行(dbg)を返す。ryon の回は None(回した座標は組み直さない)"""
    st = sk.rsplit("_", 1)[0]; f = P + f"rq_{ver}_{st}_tj/{j['task']}_ep{j['ep']}.npz"
    if not os.path.exists(f) or any(d["ry"][0] for d in E): return None
    T = np.load(f)["traj"]; dds = [d["pb"]["dd"] + d["e"][2] + d["r1"][2] for d in E if d.get("pb")]
    if not dds: return None
    ZL = float(np.mean(dds)); X = []; wp = zp = None; opn = False
    for d in E:
        t = d["t"]; e = np.array(d["e"]); w = d["w"]; q = T[min(t, len(T) - 1), 3:7]; opn = opn or w > .036
        dw = 0.0 if wp is None else w - wp; dz = 1.0 if zp is None else e[2] - zp; wst = wp is not None and abs(w - wp) < 2e-4; wp = w; zp = e[2]
        r0 = np.array(d["r0"]); r1 = np.array(d["r1"]); pr = np.array(d["prior"])
        x = np.concatenate([[0, 0, 0], aa(q), [w, -w], r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), pr[:3] - e, pr[3:6] - e,
                            [ZL - e[2], np.tanh(d["lf"]), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], [0, 0],
                            [float(opn), float(wst), float(d["held"])], np.zeros(hd - 40)]).astype(np.float32)
        X.append(x)
    return np.array(X), np.array([d["g"] for d in E]), ZL
def fit_bow(H, mu, sd, X, g, idx):
    """bow(2 値)を、idx の step の指の出力が記録に合うように当てはめる"""
    b = torch.zeros(2, requires_grad=True); opt = torch.optim.Adam([b], lr=.05); Xt = torch.as_tensor(X[idx]); gt = torch.as_tensor(g[idx]).float()
    for _ in range(400):
        x = Xt.clone(); x[:, 35:37] = b; y = H((x - mu) / sd)[:, 6]; l = ((y - gt) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    return b.detach().numpy(), float(l)

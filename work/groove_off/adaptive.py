"""10/11 予測の記録(PARC_TE_LOG)から、平均化の方式を sim なしで比べる。
各 step t で重なっている予測 preds_i = chunk_{t-i}[i](i=0 が最新)を作り、
 (1) 今の平均化(m=0.01、回転 EMA 0.5)を再現して実走の行動とビット一致を確認
 (2) 食い違い d_t(重なった予測の並進のばらつき)の分布、失敗本の掴む前後での d_t
 (3) 適応版: a = α·平均 + (1−α)·最新、α = exp(−(d/τ)²) を τ で振り、滑らかさ(並進 2 階差)と最新からの距離を測る"""
import numpy as np, json, glob, os, sys
os.chdir(os.path.expanduser("~/dev/PARC2026_pre"))
M = 0.01; EMA = 0.5
def te_actions(L, tau=None, kind="std"):
    T = len(L); out = []; rot = None; ds = []
    for t in range(T):
        idx = [s for s in range(max(0, t - 7), t + 1)]           # 古い順
        P = np.stack([L[s][t - s] for s in idx])
        w = np.exp(-M * np.arange(len(P))); a = (P * w[:, None]).sum(0) / w.sum()
        g = a[6]; a[6] = np.sign(g) if g != 0 else P[-1, 6]
        d = float(np.linalg.norm(P[:, :3] - P[:, :3].mean(0), axis=1).max()) if len(P) > 1 else 0.0
        ds.append(d)
        if tau is not None:
            al = float(np.exp(-(d / tau) ** 2)); a[:6] = al * a[:6] + (1 - al) * P[-1, :6]
        if rot is not None: a[3:6] = EMA * a[3:6] + (1 - EMA) * rot
        rot = a[3:6].copy(); out.append(a.astype(np.float32))
    return np.stack(out), np.array(ds)
def match(logdir, evaldirs):
    acts = {}
    for d in evaldirs:
        for f in glob.glob(f"work/eval_te_{d}/*.npz"):
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); ep = m["episodes"][0]
            acts[m["task_id"]] = (z["action_0"], ep)
    res = []
    for f in sorted(glob.glob(f"{logdir}/ep*.npy")):
        L = np.load(f); A, _ = te_actions(L)
        hit = [k for k, (a, ep) in acts.items() if len(a) >= len(A) and np.array_equal(a[:len(A)], A)]
        res.append((f, L, hit[0] if hit else None, acts.get(hit[0], (None, None))[1] if hit else None))
    return res
if __name__ == "__main__":
    for tr, ev in (("t1", ["lg_t1"]), ("t2", ["lg_t2"])):
        R = match(f"work/telog/{tr}", ev)
        print(tr, "記録", len(R), "実走と一致", sum(r[2] is not None for r in R))

def variants(L, mode, tau_lo=None, tau_hi=None, r0=None, m_new=1.5, rate=0.3):
    """mode: te / dis(食い違い)/ phase(局面)/ both。重み w_j ∝ exp(−(M + λ(m_new − M))·age_j)、age は最新 0。λ は 1 step の変化を rate で制限。"""
    T = len(L); out = []; rot = None; lam = 0.0; lams = []
    for t in range(T):
        idx = list(range(max(0, t - 7), t + 1)); P = np.stack([L[s][t - s] for s in idx]); age = np.arange(len(P))[::-1]
        new = L[t]                                                   # 最新のチャンク
        D = float(np.median(np.linalg.norm(P[:, :3] - P[-1, :3], axis=1))) if len(P) > 1 else 0.0
        v = np.linalg.norm(new[:, :3], axis=1); rr = v.min() / (np.median(v) + 1e-6)
        gs = np.sign(new[:, 6]); g_sw = next((k for k in range(1, 8) if gs[k] != gs[0]), 99)
        lph = max(1.0 if g_sw <= 3 else 0.0, float(np.clip((r0 - rr) / r0, 0, 1))) if r0 else 0.0
        ldis = float(np.clip((D - tau_lo) / (tau_hi - tau_lo), 0, 1)) if tau_lo is not None else 0.0
        tgt = {"te": 0.0, "dis": ldis, "phase": lph, "both": ldis * (1.0 if lph > 0 else 0.0)}[mode] if mode != "both2" else max(lph * ldis, 0)
        lam = lam + float(np.clip(tgt - lam, -rate, rate)); lams.append(lam)
        w = np.exp(-(M + lam * (m_new - M)) * age); a = (P * w[:, None]).sum(0) / w.sum()
        g = a[6]; a[6] = np.sign(g) if g != 0 else P[-1, 6]
        if rot is not None: a[3:6] = EMA * a[3:6] + (1 - EMA) * rot
        rot = a[3:6].copy(); out.append(a)
    return np.stack(out), np.array(lams)
def feats(L):
    Ds = []; rs = []
    for t in range(len(L)):
        idx = list(range(max(0, t - 7), t + 1)); P = np.stack([L[s][t - s] for s in idx])
        if len(P) > 1: Ds.append(float(np.median(np.linalg.norm(P[:, :3] - P[-1, :3], axis=1))))
        v = np.linalg.norm(L[t][:, :3], axis=1); rs.append(v.min() / (np.median(v) + 1e-6))
    return Ds, rs

def select_coh(L, rad=None):
    """重なった予測の中から直前 2 手の外挿に一番近いものを選ぶ。rad があれば選んだ予測から rad 以内の予測だけ平均(上下を削った平均の代わり)。"""
    T = len(L); out = []; rot = None; prev = []
    for t in range(T):
        P = np.stack([L[s][t - s] for s in range(max(0, t - 7), t + 1)])
        if len(prev) >= 2: ref = 2 * prev[-1] - prev[-2]
        elif prev: ref = prev[-1]
        else: ref = P[-1, :3]
        k = int(np.argmin(np.linalg.norm(P[:, :3] - ref, axis=1)))
        if rad is None: a = P[k].copy()
        else:
            sel = np.linalg.norm(P[:, :3] - P[k, :3], axis=1) <= rad
            w = np.exp(-M * np.arange(len(P)))[sel]; a = (P[sel] * w[:, None]).sum(0) / w.sum()
            g = a[6]; a[6] = np.sign(g) if g != 0 else P[-1, 6]
        if rot is not None: a[3:6] = EMA * a[3:6] + (1 - EMA) * rot
        rot = a[3:6].copy(); out.append(a); prev.append(a[:3].copy())
    return np.stack(out)

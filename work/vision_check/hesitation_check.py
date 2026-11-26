"""10/04 仮説「学習データの 1 本の中の迷い(掴み直し・グリッパの揺れ・反対向きの接近)を、モデルが写して失敗する」をログで確かめる。
学習データ = R1 の学習データ(dpo_data + pool_pi05 の見本、成功のみ)。振る舞い = R1 の Mac 走行記録(全結果)。基タスク単位で突き合わせ、
π 自身の走行の成功率(難しさ)で揃えた偏相関も出す。2 回掴むのが正しい基タスクは人手デモから判定して掴み直しの集計から外す。"""
import glob, json, sys
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "oft_gpu")
from make_mix import approach_mode
stems = sorted(p.split("/")[-1][:-4] for p in glob.glob("work/pool_human_lp40/*.npz"))
UNS = [l.strip() for l in open("work/evalcfg/unsolvable_base.txt") if l.strip()]
def base(tid):
    c = [s for s in stems if tid == s or tid.startswith(s + "_")]
    return max(c, key=len) if c else None
def grip_runs(g):
    s = np.where(np.asarray(g) > 0, 1, -1); out = []; st = 0
    for t in range(1, len(s) + 1):
        if t == len(s) or s[t] != s[st]: out.append((int(s[st]), t - st)); st = t
    return out
def feats(a):
    a = np.asarray(a, np.float64); R = grip_runs(a[:, 6])
    long_close = [L for s, L in R if s > 0 and L >= 4]
    # 閉じ区間の間の開き区間(先頭・末尾は除く)
    gaps = [L for k, (s, L) in enumerate(R) if s < 0 and 0 < k < len(R) - 1]
    return {"n_long_close": len(long_close), "regrasp": len(long_close) >= 2 and any(g >= 4 for g in gaps),
            "flicker": any(g <= 3 for g in gaps) or any(s > 0 and L <= 3 for s, L in R[1:-1]), "mode": approach_mode(a)}
def ang(a, b): d = abs(int(a) - int(b)) % 8; return min(d, 8 - d) * 45
# 2 回掴むのが正しい基タスク(人手デモの長い閉じ区間の中央値 ≥ 2)
multi = set()
for s in stems:
    z = np.load(f"work/pool_human_lp40/{s}.npz", allow_pickle=True); m = json.loads(str(z["meta"].item()))
    ns = [feats(z[f"action_{i}"])["n_long_close"] for i, e in enumerate(m["episodes"]) if e.get("success") and f"action_{i}" in z.files]
    if ns and np.median(ns) >= 2: multi.add(s)
def collect(pats, only_success):
    by = defaultdict(list)
    for pat in pats:
        for f in glob.glob(f"{pat}/*.npz"):
            try:
                z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
            except Exception: continue
            b = base(m.get("task_id", ""))
            if b is None or b in UNS: continue
            for i, e in enumerate(m.get("episodes", [])):
                if only_success and not e.get("success"): continue
                if f"action_{i}" not in z.files: continue
                by[b].append({**feats(z[f"action_{i}"]), "succ": bool(e.get("success")), "col": bool(e.get("collided")), "steps": int(e.get("steps", 0))})
    return by
train = collect(["work/dpo_data", "work/vision_check/hf_samples/pool_pi05"], True)
r1 = collect(["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_deep"], False)
pi = collect(["work/pool_mac_t12_pi", "work/pool_mac_t12_pi_rb"], False)
rows = []
for b in stems:
    if b in UNS or len(train.get(b, [])) < 8 or len(r1.get(b, [])) < 30: continue
    T, Rr, P = train[b], r1[b], pi.get(b, [])
    tm = Counter(x["mode"] for x in T if x["mode"] not in (None, "V")); maj = tm.most_common(1)[0][0] if tm else None
    def opp(L): L2 = [x["mode"] for x in L if x["mode"] not in (None, "V")]; return np.mean([ang(m, maj) >= 90 for m in L2]) if (maj and L2) else np.nan
    rows.append({"base": b, "multi": b in multi, "n_train": len(T), "n_r1": len(Rr),
                 "t_regrasp": np.mean([x["regrasp"] for x in T]), "t_flicker": np.mean([x["flicker"] for x in T]), "t_opp": opp(T),
                 "r_regrasp": np.mean([x["regrasp"] for x in Rr]), "r_flicker": np.mean([x["flicker"] for x in Rr]), "r_opp": opp(Rr),
                 "r_fail": 1 - np.mean([x["succ"] for x in Rr]), "r_timeout": np.mean([(not x["succ"]) and (not x["col"]) for x in Rr]),
                 "pi_fail": (1 - np.mean([x["succ"] for x in P])) if len(P) >= 20 else np.nan})
print(f"基タスク {len(rows)}(2 回掴むのが正しい {sum(r['multi'] for r in rows)} は掴み直しの比較から外す)")
def corr(x, y, rs, ctrl=None):
    rs = [r for r in rs if not np.isnan(r[x]) and not np.isnan(r[y]) and (ctrl is None or not np.isnan(r[ctrl]))]
    if len(rs) < 8: return "n<8"
    a = np.array([r[x] for r in rs]); b = np.array([r[y] for r in rs])
    rho, p = spearmanr(a, b)
    s = f"ρ={rho:+.2f} p={p:.3f} n={len(rs)}"
    if ctrl:
        from scipy.stats import rankdata
        ra, rb, rc = rankdata(a), rankdata(b), rankdata([r[ctrl] for r in rs])
        res = lambda u: u - np.polyval(np.polyfit(rc, u, 1), rc)
        pr = np.corrcoef(res(ra), res(rb))[0, 1]
        s += f" | 難しさ(π の失敗率)で揃えた偏相関 {pr:+.2f}"
    return s
single = [r for r in rows if not r["multi"]]
print("① 写しているか: 学習データの掴み直し率 → R1 の掴み直し率:", corr("t_regrasp", "r_regrasp", single, "pi_fail"))
print("   学習データの揺れ率 → R1 の揺れ率:", corr("t_flicker", "r_flicker", rows, "pi_fail"))
print("   学習データの反対向き率 → R1 の反対向き率:", corr("t_opp", "r_opp", rows, "pi_fail"))
print("② 害があるか: 学習データの掴み直し率 → R1 の失敗率:", corr("t_regrasp", "r_fail", single, "pi_fail"))
print("   学習データの掴み直し率 → R1 の時間切れ率:", corr("t_regrasp", "r_timeout", single, "pi_fail"))
print("   学習データの揺れ率 → R1 の失敗率:", corr("t_flicker", "r_fail", rows, "pi_fail"))
print("   学習データの反対向き率 → R1 の失敗率:", corr("t_opp", "r_fail", rows, "pi_fail"))
print("③ 参考: π の失敗率 → R1 の失敗率(難しさの共通成分):", corr("pi_fail", "r_fail", rows))
json.dump(rows, open("work/vision_check/hesitation_rows.json", "w"), ensure_ascii=False, indent=0, default=float)
print("\n掴み直しの多い基タスク(学習データ):")
for r in sorted(single, key=lambda r: -r["t_regrasp"])[:8]:
    print(f"  {r['base'][:62]:62s} 学習 掴み直し {100*r['t_regrasp']:3.0f}% 揺れ {100*r['t_flicker']:3.0f}% | R1 掴み直し {100*r['r_regrasp']:3.0f}% 失敗 {100*r['r_fail']:3.0f}% 時間切れ {100*r['r_timeout']:3.0f}% | π 失敗 {100*r['pi_fail']:3.0f}%")

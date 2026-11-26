"""★ 11/21 成功した本の中で、step が長い本はほかの項目(jerk・経路・SPARC・停滞)も一緒に悪いのかを見る(ユーザーの指示の点検)。
   軌跡(PARC_T3_TRAJ)から採点と同じ式(smq_metrics.py と同じ)。step との順位相関と、step の帯ごとの中央値、指の切り替えの回数。
   usage: smq_bal.py <tj dir> [<tj dir> ...]"""
import numpy as np, json, glob, sys, math
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, q, jq, act = T[:, :3], T[:, 3:7], T[:, 7:14], T[:, 14:21]
        if not (m["done"] and not m["collided"]): continue
        J = lambda x: np.linalg.norm(np.diff(x, 3, axis=0) / 0.05 ** 3, axis=1)
        q = q / np.linalg.norm(q, axis=1, keepdims=True); j, jj = J(p), J(jq); sp = np.linalg.norm(np.diff(p, axis=0), axis=1); g = np.sign(act[:, 6]); g = g[g != 0]
        rows.append(dict(steps=m["steps"], aj=j.mean(), rj=math.sqrt((j ** 2).mean()), jaj=jj.mean(), jrj=math.sqrt((jj ** 2).mean()), cpl=sp.sum(), jpl=np.linalg.norm(np.diff(jq, axis=0), axis=1).sum(),
                         opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(), sparc=compute_sparc(p, 0.05), still=100 * float((sp < 0.003).mean()), tog=int((np.diff(g) != 0).sum())))
K = ["steps", "aj", "rj", "jaj", "jrj", "cpl", "jpl", "opl", "sparc", "still", "tog"]
N = dict(steps="step", aj="手先jerk avg", rj="手先jerk rms", jaj="関節jerk avg", jrj="関節jerk rms", cpl="位置経路m", jpl="関節経路rad", opl="姿勢経路rad", sparc="SPARC", still="停滞%", tog="指の切替")
rk = lambda v: np.argsort(np.argsort(v)).astype(float)
s = np.array([r["steps"] for r in rows], float); print(f"成功 {len(rows)} 本・step 中央 {np.median(s):.0f}(最小 {s.min():.0f}・最大 {s.max():.0f})")
print("step との順位相関:", " ".join(f"{N[k]} {np.corrcoef(rk(s), rk(np.array([r[k] for r in rows], float)))[0, 1]:+.2f}" for k in K[1:]))
B = [("〜125", s <= 125), ("126〜145", (s > 125) & (s <= 145)), ("146〜180", (s > 145) & (s <= 180)), ("181〜", s > 180)]
print("帯".ljust(8), "本".rjust(3), " ".join(N[k].rjust(11) for k in K))
for name, mk in B:
    R = [r for r, f in zip(rows, mk) if f]
    if R: print(name.ljust(8), f"{len(R):3d}", " ".join(f"{np.median([r[k] for r in R]):11.2f}" for k in K), f" 切替 3 回以上 {sum(r['tog'] >= 3 for r in R)}")
a, b_ = B[0][1], (s > 145)
print("長い帯(146〜)÷ 短い帯(〜125)の中央値の比:", " ".join(f"{N[k]} {np.median([r[k] for r, f in zip(rows, b_) if f]) / np.median([r[k] for r, f in zip(rows, a) if f]):.2f}" for k in K[:-1]))

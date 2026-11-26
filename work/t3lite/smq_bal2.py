"""★ 11/21 smq_bal.py の続き: 課題の違いを除いて見る。同じ課題の成功本どうし(ep・条件違い)で、長い本と短い本の差を項目ごとに。
   usage: smq_bal2.py <tj dir> [<tj dir> ...]"""
import numpy as np, json, glob, sys, math, collections
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
by = collections.defaultdict(list)
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, q, jq, act = T[:, :3], T[:, 3:7], T[:, 7:14], T[:, 14:21]
        if not (m["done"] and not m["collided"]): continue
        J = lambda x: np.linalg.norm(np.diff(x, 3, axis=0) / 0.05 ** 3, axis=1)
        q = q / np.linalg.norm(q, axis=1, keepdims=True); j, jj = J(p), J(jq); sp = np.linalg.norm(np.diff(p, axis=0), axis=1); g = np.sign(act[:, 6]); g = g[g != 0]
        by[m["task"]].append(dict(steps=float(m["steps"]), aj=j.mean(), jaj=jj.mean(), cpl=sp.sum(), jpl=np.linalg.norm(np.diff(jq, axis=0), axis=1).sum(),
                                  opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(), sparc=-compute_sparc(p, 0.05), still=float((sp < 0.003).sum()), tog=float((np.diff(g) != 0).sum())))
K = ["steps", "aj", "jaj", "cpl", "jpl", "opl", "sparc", "still", "tog"]
N = dict(steps="step", aj="手先jerk avg", jaj="関節jerk avg", cpl="位置経路", jpl="関節経路", opl="姿勢経路", sparc="|SPARC|", still="停滞の step 数", tog="指の切替")
P = []  # 同じ課題の中の(長い本, 短い本)の対。step の差が 10 以上の対だけ
for t, R in by.items():
    R = sorted(R, key=lambda r: r["steps"])
    for i in range(len(R)):
        for k in range(i + 1, len(R)):
            if R[k]["steps"] - R[i]["steps"] >= 10: P.append((R[k], R[i]))
print(f"課題 {len(by)}・成功 {sum(len(v) for v in by.values())} 本・同じ課題で step が 10 以上違う対 {len(P)}(step の差の中央 {np.median([a['steps'] - b['steps'] for a, b in P]):.0f})")
for k in K:
    r = np.array([a[k] / max(b[k], 1e-9) for a, b in P]); d = np.array([a[k] - b[k] for a, b in P])
    print(f"  {N[k]:14s} 長い本 ÷ 短い本 の中央 {np.median(r):.2f}・差の中央 {np.median(d):+.2f}・長い本のほうが大きい対 {int((d > 0).sum())}/{len(P)}")
d = np.array([a["steps"] - b["steps"] for a, b in P]); s = np.array([a["still"] - b["still"] for a, b in P]); g = np.array([a["tog"] - b["tog"] for a, b in P])
print(f"step の差のうち停滞の step の差が占める割合(合計の比) {s.sum() / d.sum():.2f}・指の切替が増えた対 {int((g > 0).sum())}/{len(P)}(その対の step の差の中央 {np.median(d[g > 0]) if (g > 0).any() else 0:.0f}、増えない対 {np.median(d[g <= 0]) if (g <= 0).any() else 0:.0f})")

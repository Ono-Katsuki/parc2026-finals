#!/usr/bin/env python3
"""★ 11/20 2 つの走りの軌跡(PARC_T3_TRAJ)を本ごとに対にして、両方成功の本だけで採点の 9 項目を比べる(式は smq_metrics.py = pipeline/scorer.py と同じ・dt 0.05)。
usage(リポジトリの頭で): smq_pair.py <a の軌跡の置き場の頭> <b の軌跡の置き場の頭> [--per]
   置き場の頭 = 例 /root/sim/out/kzpt_c951(→ kzpt_c951_0_tj・kzpt_c951_1_tj を読む)・Mac は work/t3lite/fxh/kzps_c951(→ kzps_c951_tj)
   出力: 項目ごとに a・b の平均と中央値、対の差の中央値、良くなった本 / 悪くなった本(jerk・経路・step・停滞は小さいほど良い、SPARC は大きいほど良い)。"""
import numpy as np, json, glob, sys, math
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
def load(h):
    d = {}
    for f in sorted(glob.glob(h + "_?_tj/*.npz") + glob.glob(h + "_tj/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, q, jq = T[:, :3], T[:, 3:7], T[:, 7:14]
        J = lambda x: np.linalg.norm(np.diff(x, 3, axis=0) / 0.05 ** 3, axis=1)
        q = q / np.linalg.norm(q, axis=1, keepdims=True); j, jj = J(p), J(jq); sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
        d[(m["task"], m["ep"])] = dict(ok=bool(m["done"]) and not m["collided"], steps=m["steps"], aj=j.mean(), rj=math.sqrt((j ** 2).mean()), jaj=jj.mean(), jrj=math.sqrt((jj ** 2).mean()),
                                       cpl=sp.sum(), jpl=np.linalg.norm(np.diff(jq, axis=0), axis=1).sum(), opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(),
                                       sparc=compute_sparc(p, 0.05), still=float((sp < 0.003).mean()))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
both = sorted(k for k in a if k in b and a[k]["ok"] and b[k]["ok"])
print(f"{sys.argv[1]}({len(a)} 本・成功 {sum(r['ok'] for r in a.values())}) → {sys.argv[2]}({len(b)} 本・成功 {sum(r['ok'] for r in b.values())})  両方成功 {len(both)} 本")
N = dict(steps="step", aj="手先 jerk avg", rj="手先 jerk rms", jaj="関節 jerk avg", jrj="関節 jerk rms", cpl="位置経路 m", jpl="関節経路 rad", opl="姿勢経路 rad", sparc="SPARC", still="停滞の割合")
for k, n in N.items():
    x = np.array([a[i][k] for i in both], float); y = np.array([b[i][k] for i in both], float); d = y - x; sg = -1 if k == "sparc" else 1; e = 1e-9 + 1e-3 * np.abs(x)
    print(f"  {n:14s} 平均 {x.mean():8.3f} → {y.mean():8.3f} ({(y.mean() / x.mean() - 1) * 100:+5.1f}%)  中央 {np.median(x):8.3f} → {np.median(y):8.3f}  良 {int((sg * d < -e).sum()):2d} 悪 {int((sg * d > e).sum()):2d} 同 {int((np.abs(d) <= e).sum()):2d}")
if "--per" in sys.argv:
    for i in both:
        if abs(a[i]["steps"] - b[i]["steps"]) or abs(a[i]["aj"] - b[i]["aj"]) > 1e-6:
            print(f"   {i[0][:52]:52s} ep{i[1]} step {a[i]['steps']} → {b[i]['steps']}  手先 {a[i]['aj']:.2f} → {b[i]['aj']:.2f}  関節 {a[i]['jaj']:.2f} → {b[i]['jaj']:.2f}  SPARC {a[i]['sparc']:.2f} → {b[i]['sparc']:.2f}  停滞 {a[i]['still']:.2f} → {b[i]['still']:.2f}")

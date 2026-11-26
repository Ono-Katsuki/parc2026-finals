"""軌跡(PARC_T3_TRAJ)から採点の 9 項目を、成功の回・失敗の回・全部の回の平均で(11/15: 点が失敗の回も含めた平均で決まる疑いの確認)。usage: smq_all.py <dir>…"""
import numpy as np, json, glob, sys, math
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
K = ["steps", "aj", "rj", "jaj", "jrj", "cpl", "jpl", "opl", "sparc"]
for d in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, q, jq = T[:, :3], T[:, 3:7], T[:, 7:14]
        J = lambda x: np.linalg.norm(np.diff(x, 3, axis=0) / 0.05 ** 3, axis=1)
        q = q / np.linalg.norm(q, axis=1, keepdims=True); j, jj = J(p), J(jq)
        rows.append(dict(task=m["task"][:30], ep=m["ep"], ok=bool(m["done"] and not m["collided"]), steps=m["steps"], aj=j.mean(), rj=math.sqrt((j ** 2).mean()), jaj=jj.mean(), jrj=math.sqrt((jj ** 2).mean()),
                         cpl=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), jpl=np.linalg.norm(np.diff(jq, axis=0), axis=1).sum(), opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(), sparc=compute_sparc(p, 0.05)))
    print("==", d, "step / 手先 jerk avg・rms / 関節 jerk avg・rms / 位置経路 / 関節経路 / 姿勢経路 / SPARC")
    for r in rows: print(("○" if r["ok"] else "×"), f"{r['task']:30s} {r['ep']}", " ".join(f"{r[k]:8.2f}" for k in K))
    for n, g in (("成功", [r for r in rows if r["ok"]]), ("失敗", [r for r in rows if not r["ok"]]), ("全部", rows)):
        if g: print(f"{n} {len(g)} 本の平均:", " ".join(f"{np.nanmean([r[k] for r in g]):8.2f}" for k in K))

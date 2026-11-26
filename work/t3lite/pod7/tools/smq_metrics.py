"""軌跡(eval_t3_policy の PARC_T3_TRAJ)から採点の 9 項目(pipeline/scorer.py と同じ式、dt 0.05)。成功した本だけの中央値と 1 本ごと。"""
import numpy as np, json, glob, sys, math
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, q, jq, act = T[:, :3], T[:, 3:7], T[:, 7:14], T[:, 14:21]
    J = lambda x: np.linalg.norm(np.diff(x, 3, axis=0) / 0.05 ** 3, axis=1)
    q = q / np.linalg.norm(q, axis=1, keepdims=True); j, jj = J(p), J(jq)
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    rows.append(dict(task=m["task"][:46], ep=m["ep"], ok=m["done"] and not m["collided"], steps=m["steps"], aj=j.mean(), rj=math.sqrt((j ** 2).mean()), jaj=jj.mean(), jrj=math.sqrt((jj ** 2).mean()),
                     cpl=sp.sum(), net=float(np.linalg.norm(p[-1] - p[0])), jpl=np.linalg.norm(np.diff(jq, axis=0), axis=1).sum(), opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(),
                     sparc=compute_sparc(p, 0.05), still=float((sp < 0.003).mean()), zero=float((np.abs(act[:, :6]).max(1) < 1e-6).mean()), vmax=sp.max() * 100, vmean=sp.mean() * 100))
K = ["steps", "aj", "rj", "jaj", "jrj", "cpl", "jpl", "opl", "sparc", "still", "zero", "vmax", "vmean"]
print("項目: step / 手先 jerk avg・rms / 関節 jerk avg・rms / 位置経路 m / 関節経路 rad / 姿勢経路 rad / SPARC / 停滞(<0.3cm/step)の割合 / 0 行動の割合 / 最大・平均の速さ cm/step")
for r in rows:
    print(("○" if r["ok"] else "×"), f"{r['task']:46s} {r['ep']}", " ".join(f"{r[k]:7.2f}" for k in K))
S = [r for r in rows if r["ok"]]
print(f"成功 {len(S)} 本の中央値:", " ".join(f"{k} {np.median([r[k] for r in S]):.2f}" for k in K))
print("参考(T1 80 課題・成功本): OFT R1 手先 avg 3.61 / 平均化 2.28、step 122、位置経路/直線 1.54、SPARC -2.22、停滞 10%、平均 0.82cm/step")

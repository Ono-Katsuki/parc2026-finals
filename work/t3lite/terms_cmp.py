"""★ 11/21 測定専用(軽い計算だけ): T3 の軌跡(traj の npz)と π の結果(state_0 の npz)の成功本を、同じ式で並べる。
   項目: step / 手先 jerk avg・rms / 位置経路 m / 始点→終点の直線 m / 経路÷直線 / 姿勢経路 rad / SPARC / 速さの山の数(0.3cm/step を下から上へ越えた回数)/ 最大・平均の速さ cm/step
   usage: terms_cmp.py <名前=置き場> [<名前=置き場> …]"""
import sys, glob, json, math, numpy as np
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
K = ["step", "aj", "rj", "cpl", "net", "ratio", "opl", "sparc", "humps", "vmax", "vmean"]
for a in sys.argv[1:]:
    name, D = a.split("=", 1); rows = []
    for f in sorted(glob.glob(D + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        if "traj" in z.files:
            if not (m["done"] and not m["collided"]): continue
            p, q = z["traj"][:, :3], z["traj"][:, 3:7]
        else:
            if not m["episodes"][0]["success"]: continue
            p, q = z["state_0"][:, :3], z["state_0"][:, 3:7]
        j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1); sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
        q = q / np.linalg.norm(q, axis=1, keepdims=True); up = int(((sp[1:] >= 0.003) & (sp[:-1] < 0.003)).sum()) + int(sp[0] >= 0.003)
        net = float(np.linalg.norm(p[-1] - p[0]))
        rows.append(dict(step=len(p), aj=j.mean(), rj=math.sqrt((j ** 2).mean()), cpl=sp.sum(), net=net, ratio=sp.sum() / max(net, 1e-6), opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(),
                         sparc=compute_sparc(p, 0.05), humps=up, vmax=sp.max() * 100, vmean=sp.mean() * 100))
    print(f"{name:14s} 成功 {len(rows):3d} 本の中央値: " + "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}" for k in K))

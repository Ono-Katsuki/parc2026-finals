"""★ 11/21 測定専用(運動学だけの見積もり = 通しの測定ではない): T3 の成功本の手先の軌跡を「同じ道筋のまま時間だけ付け直す」と SPARC(採点と同じ式)がどう変わるか。
   条件: 実測 / 止まり(<0.1cm/step)を抜く / 速さの上限 c cm/step(速い step を引き延ばす)/ 上限 + 止まり抜き / 道筋を一定の速さでなぞる(長さは実測と同じ)。
   usage: sparc_cf2.py <軌跡の置き場> [<軌跡の置き場> …]"""
import sys, glob, json, numpy as np
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc

def retime(p, dur):
    """元の step i(変位 p[i+1]-p[i])に新しい長さ dur[i] を与え、整数の時刻で線形に読み直す"""
    t = np.concatenate([[0.0], np.cumsum(dur)]); n = int(np.ceil(t[-1])); tt = np.arange(n + 1, dtype=float).clip(0, t[-1])
    return np.stack([np.interp(tt, t, p[:, k]) for k in range(3)], 1)

def cap(p, c, drop=False):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100; dur = np.maximum(1.0, d / c)
    if drop: dur = np.where(d < 0.1, 0.0, dur)
    return retime(p, dur)

rows = []
for D in sys.argv[1:]:
    for f in sorted(glob.glob(D + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"]))
        if not (m["done"] and not m["collided"]): continue
        p = z["traj"][:, :3]; d = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100
        r = {"実測": p, "止まり抜き": retime(p, np.where(d < 0.1, 0.0, 1.0))}
        for c in (1.0, 0.8, 0.6): r[f"上限 {c}"] = cap(p, c); r[f"上限 {c} + 止まり抜き"] = cap(p, c, True)
        s = np.concatenate([[0.0], np.cumsum(d)]); r["一定の速さ"] = np.stack([np.interp(np.linspace(0, s[-1], len(p)), s, p[:, k]) for k in range(3)], 1)
        rows.append({k: (len(v), compute_sparc(v, 0.05)) for k, v in r.items()})
print(f"成功 {len(rows)} 本の中央値")
for k in rows[0]:
    print(f"  {k:22s} step {np.median([r[k][0] for r in rows]):6.1f}  SPARC {np.median([r[k][1] for r in rows]):.3f}")

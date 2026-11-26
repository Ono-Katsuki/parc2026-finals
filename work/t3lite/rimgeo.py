# ★ 11/10 夜 縁つまみを見える情報だけで決めるための実測: 掴む物ごとの縁の半径・高さと、指の閉じる向き(手先の向きから出せるか)
import json, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import mini_dagger as M
L, B, I = sys.argv[1], sys.argv[2], sys.argv[3]; rows = []
for n in [l.strip() for l in open(L) if l.strip() and not l.startswith("#")]:
    bp = Path(B) / f"{n}.bddl"; ip = Path(I) / f"{n}.pruned_init"
    try:
        sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None); sc.reset(0)
        c, ztop, zbot, r_in, r_out = M.rim_geometry(sc.env, sc.obj); u = M.finger_axis(sc.env); q = np.asarray(sc.o["robot0_eef_quat"], float)
        rows.append(dict(task=n, obj=sc.obj, r_in=float(r_in), r_out=float(r_out), ztop=float(ztop - sc.op()[2]), zbot=float(zbot - sc.op()[2]), coff=[float(v) for v in (np.asarray(c)[:2] - sc.op()[:2])], u=[float(v) for v in u], quat=[float(v) for v in q]))
        print(f"{sc.obj[:34]:34s} r_in {r_in*100:5.1f} r_out {r_out*100:5.1f} 上端 {(ztop - sc.op()[2])*100:5.1f} 中心ずれ {np.round((np.asarray(c)[:2] - sc.op()[:2])*100,1)} 指の向き {np.round(u,2)} quat {np.round(q,2)}", flush=True)
        sc.env.close()
    except BaseException as e: print("失敗", n[:60], type(e).__name__, str(e)[:80], flush=True)
json.dump(rows, open(sys.argv[4], "w"), ensure_ascii=False); print("RIMGEO_DONE", len(rows), flush=True)

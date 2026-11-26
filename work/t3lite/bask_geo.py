# 11/14 測定専用: 籠の中の物の傾き・上端と籠の壁の上端(順方向の終わりの init。公式は直立 + yaw 乱数)
import sys, os, numpy as np, torch
from pathlib import Path
av = sys.argv; sys.argv = av[:1]
sys.path.insert(0, "work/t3lite"); import mini_dagger as M
sys.argv = av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
for name in av[1:]:
    bp = Path("work/t3lite/gtr_bddl") / f"{name}.bddl"; ip = Path("work/t3_gtr_init_h") / f"{name}.pruned_init"
    sc = M.Scene(bp, torch.load(ip, weights_only=False))
    sc.reset(0); Vb = M.geom_verts(sc.env, "basket_1"); bo = np.asarray(sc.o["basket_1_pos"])
    print(name[20:75], "運ぶ物", sc.obj, f"籠 原点 {np.round(bo,3).tolist()} 壁の上端 {Vb[:,2].max():.3f} 底 {Vb[:,2].min():.3f} x {Vb[:,0].min():.3f}〜{Vb[:,0].max():.3f} y {Vb[:,1].min():.3f}〜{Vb[:,1].max():.3f}", flush=True)
    for ep in range(int(os.environ.get("NEPS", 2))):
        sc.reset(ep); q = np.asarray(sc.o[sc.obj + "_quat"]); tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[0] ** 2 + q[1] ** 2), -1, 1))); V = M.geom_verts(sc.env, sc.obj); o = np.asarray(sc.o[sc.obj + "_pos"])
        print(f"  ep{ep} 傾き {tilt:.0f}° 原点 {np.round(o,3).tolist()} 上端 {V[:,2].max():.3f} 下端 {V[:,2].min():.3f} 物の最長 {np.ptp(V,axis=0).max():.3f}", flush=True)

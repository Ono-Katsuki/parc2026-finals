# 11/14 測定専用: 入れ子の椀の縁の高さの差と、指の先が手先の点(eef)よりどれだけ下まであるか
import sys, os, numpy as np, torch
from pathlib import Path
av = sys.argv; sys.argv = av[:1]
sys.path.insert(0, "work/t3lite"); import mini_dagger as M
sys.argv = av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
for name in av[1:]:
    bp = Path("work/t3lite/gtr_bddl") / f"{name}.bddl"; ip = Path("work/t3_gtr_init_h") / f"{name}.pruned_init"
    sc = M.Scene(bp, None if os.environ.get("NOINIT") else torch.load(ip, weights_only=False))
    for ep in range(int(os.environ.get("NEPS", 1))):
        sc.reset(ep); c, ztop, zbot, r_in, r_out = M.rim_geometry(sc.env, sc.obj); q = np.asarray(sc.o[sc.obj + "_quat"]); tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[0] ** 2 + q[1] ** 2), -1, 1)))
        print(f"  ep{ep} 運ぶ椀 高さ {ztop - zbot:.4f} 縁の上 {ztop:.4f} 傾き {tilt:.1f}° 中心 {np.round(c, 3)}")
    sc.reset(0); sim = sc.env.sim; m = sim.model; d = sim.data
    print(name[:60], "運ぶ物", sc.obj)
    for k in sorted(k[:-4] for k in sc.o if k.endswith("_pos") and "bowl" in k and "_to_" not in k):
        c, ztop, zbot, r_in, r_out = M.rim_geometry(sc.env, k); print(f"  {k} 中心 {np.round(c,3)} 縁の上 {ztop:.4f} 底 {zbot:.4f} 内半径 {r_in:.4f} 外半径 {r_out:.4f} 原点z {float(np.asarray(sc.o[k+'_pos'])[2]):.4f}")
    e = sc.eef()
    for g in range(m.ngeom):
        n = m.geom_id2name(g) or ""
        if "finger" in n and "collision" in n:
            p = d.geom_xpos[g]; sz = m.geom_size[g]; R = d.geom_xmat[g].reshape(3, 3); ext = np.abs(R) @ sz
            print(f"  {n} 中心−手先 {np.round(p - e, 4)} z の下端−手先 {p[2] - ext[2] - e[2]:+.4f} 上端 {p[2] + ext[2] - e[2]:+.4f} 型 {m.geom_type[g]} size {np.round(sz,4)}")

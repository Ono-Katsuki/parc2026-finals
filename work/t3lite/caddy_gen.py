#!/usr/bin/env python3
"""★ 11/12 仕切り箱(caddy)の本: 有効な init(work/t3_gtr_init_c、物差し)の本を少しずらして置き直し、学習用の init を増やす(手本作り用。提出物には入らない)。
   ずらし = 水平 ±1.2cm・yaw N(0, 12°)・半分は 180° 反転 → 25 step 静止 →「仕切りの中で直立・接触は仕切り箱だけ」を満たす本だけ残す。
   物差し(init_c)と位置 3mm・yaw 3° 以内で重なるものは捨てる(学習と物差しを初期状態で分ける)。
   usage: caddy_gen.py --out work/t3_gtr_init_c2 [--n 40] [--tries 160]"""
import argparse, math, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--bddl-dir", default=str(R / "work/t3lite/gtr_bddl")); ap.add_argument("--src", default=str(R / "work/t3_gtr_init_c")); ap.add_argument("--out", default=str(R / "work/t3_gtr_init_c2")); ap.add_argument("--n", type=int, default=40); ap.add_argument("--tries", type=int, default=160); ap.add_argument("--key", default="caddy"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); sys.argv = [sys.argv[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from scipy.spatial.transform import Rotation as Rt
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tot = 0; rng = np.random.default_rng(a.seed)
def look(sc):   # → (直立・底の高さ・接触が仕切り箱だけ か, 位置, yaw[度])
    ev = sc.env.env; mdl = ev.sim.model; q = sc.o[sc.obj + "_quat"]; Rm = Rt.from_quat(q).as_matrix(); p = sc.op()
    og = {mdl.geom_name2id(g) for g in ev.get_object(sc.obj).contact_geoms}; rest = set()
    for ci in range(ev.sim.data.ncon):
        cn = ev.sim.data.contact[ci]
        for ga, gb in ((cn.geom1, cn.geom2), (cn.geom2, cn.geom1)):
            if ga in og and gb not in og: rest.add(re.sub(r"_g\d+$|_collision$", "", mdl.geom_id2name(gb) or mdl.body_id2name(mdl.geom_bodyid[gb]) or "?"))
    zlo = min(float(ev.sim.data.geom_xpos[g][2] - (np.abs(ev.sim.data.geom_xmat[g].reshape(3, 3)) @ mdl.geom_size[g])[2]) for g in og)
    yaw = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])))
    return bool(Rm[2, 2] > 0.995 and 0.895 < zlo < 0.906 and rest and all("caddy" in r for r in rest)), p.copy(), yaw
for bp in sorted(Path(a.bddl_dir).glob(f"*{a.key}*.bddl")):
    n = bp.stem; ip = Path(a.src) / f"{n}.pruned_init"
    if not ip.exists(): print("init なし", n[:70]); continue
    S = [np.asarray(x) for x in torch.load(ip, weights_only=False)]; sc = M.Scene(bp, np.stack(S)); ev = sc.env.env; dim = sc.env.robots[0].action_dim
    ad = ev.sim.model.get_joint_qpos_addr(ev.get_object(sc.obj).joints[0])[0]; av = ev.sim.model.get_joint_qvel_addr(ev.get_object(sc.obj).joints[0])[0]
    base = []
    for i in range(len(S)): sc.reset(i); ok, p, y = look(sc); base.append((p, y))
    keep = []; seen = []
    def far(p, y, L, dp, dy): return all(np.abs(p[:2] - q[:2]).max() > dp or abs(M.wr(y - z)) > dy for q, z in L)
    for t in range(a.tries):
        if len(keep) >= a.n: break
        sc.reset(t % len(S)); qp = ev.sim.data.qpos.copy(); qv = ev.sim.data.qvel.copy()
        dyaw = rng.normal(0, 12) + (180 if rng.random() < .5 else 0); qp[ad:ad + 2] += rng.uniform(-.012, .012, 2); qp[ad + 2] += .004
        w, x, y_, z = qp[ad + 3:ad + 7]; r = Rt.from_euler("z", dyaw, degrees=True) * Rt.from_quat([x, y_, z, w]); q = r.as_quat(); qp[ad + 3:ad + 7] = [q[3], q[0], q[1], q[2]]; qv[av:av + 6] = 0
        ev.sim.data.qpos[:] = qp; ev.sim.data.qvel[:] = qv; ev.sim.forward()
        for _ in range(25): sc.o, _, _, _ = sc.env.step(np.zeros(dim))
        ok, p, y = look(sc); p1 = p.copy()
        for _ in range(10): sc.o, _, _, _ = sc.env.step(np.zeros(dim))
        ok2, p2, y2 = look(sc)
        if not (ok and ok2) or np.abs(p2 - p1).max() > .0005: continue   # まだ動いている本は捨てる
        if not far(p2, y2, base, .003, 3) or not far(p2, y2, seen, .003, 2): continue
        seen.append((p2, y2)); keep.append(np.asarray(ev.sim.get_state().flatten()).copy())
    sc.env.close(); tot += len(keep)
    if keep: torch.save(np.stack(keep), out / f"{n}.pruned_init")
    print(f"{n[2:15]} {n.split('in_the_')[1][:5]}: 物差し {len(S)} → 新しい有効 {len(keep)}(試行 {t + 1})  yaw {sorted(round(s[1]) for s in seen)[:40]}", flush=True)
print("CADDY_GEN_DONE", tot)

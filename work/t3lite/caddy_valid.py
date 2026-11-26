#!/usr/bin/env python3
"""★ 11/12 仕切り箱(caddy)の本: 「本が仕切りの中で直立している」init だけを集めた置き場を作る(手本作り・物差し用。提出物には入らない)。
   順方向の終わりの状態(init_h)・置き直し(init_z / init_zb)の仕切り箱 10 課題は 60 本中 26〜27 本しか有効でなかった(床・机の上・傾き)。
   usage: caddy_valid.py --out work/t3_gtr_init_c [--src work/t3_gtr_init_h,work/t3_gtr_init_z,work/t3_gtr_init_zb] [--n 8]"""
import argparse, os, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--bddl-dir", default=str(R / "work/t3lite/gtr_bddl")); ap.add_argument("--src", default="work/t3_gtr_init_h,work/t3_gtr_init_z,work/t3_gtr_init_zb"); ap.add_argument("--out", default=str(R / "work/t3_gtr_init_c")); ap.add_argument("--n", type=int, default=8); ap.add_argument("--key", default="caddy")
a = ap.parse_args(); sys.argv = [sys.argv[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from scipy.spatial.transform import Rotation as Rt
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tot = 0
for bp in sorted(Path(a.bddl_dir).glob(f"*{a.key}*.bddl")):
    n = bp.stem; S = []
    for d in a.src.split(","):
        ip = R / d / f"{n}.pruned_init"
        if ip.exists(): S += [np.asarray(x) for x in torch.load(ip, weights_only=False)]
    if not S: print("init なし", n[:70]); continue
    sc = M.Scene(bp, np.stack(S)); keep = []; seen = set(); ev = None
    for i in range(len(S)):
        sc.reset(i); ev = sc.env.env; mdl = ev.sim.model; q = sc.o[sc.obj + "_quat"]; Rm = Rt.from_quat(q).as_matrix(); p = sc.op()
        og = {mdl.geom_name2id(g) for g in ev.get_object(sc.obj).contact_geoms}; rest = set()
        for ci in range(ev.sim.data.ncon):
            cn = ev.sim.data.contact[ci]
            for ga, gb in ((cn.geom1, cn.geom2), (cn.geom2, cn.geom1)):
                if ga in og and gb not in og: rest.add(re.sub(r"_g\d+$|_collision$", "", mdl.geom_id2name(gb) or mdl.body_id2name(mdl.geom_bodyid[gb]) or "?"))
        zlo = min(float(ev.sim.data.geom_xpos[g][2] - (np.abs(ev.sim.data.geom_xmat[g].reshape(3, 3)) @ mdl.geom_size[g])[2]) for g in og)
        yaw = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))); k = (round(float(p[0]), 3), round(float(p[1]), 3), round(yaw))
        if Rm[2, 2] > 0.995 and 0.895 < zlo < 0.906 and rest and all("caddy" in r for r in rest) and k not in seen: seen.add(k); keep.append((S[i], p.copy(), yaw))
    sc.env.close(); keep = keep[:a.n]; tot += len(keep)
    if keep: torch.save(np.stack([k[0] for k in keep]), out / f"{n}.pruned_init")
    print(f"{n[2:15]} {n.split('in_the_')[1][:5]}: 候補 {len(S)} → 有効・重複なし {len(keep)}  yaw {[round(k[2]) for k in keep]}", flush=True)
print("CADDY_VALID_DONE", tot)

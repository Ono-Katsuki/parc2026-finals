#!/usr/bin/env python3
"""★ 11/10 本当の位置の先生を 1 試行ずつ追う(測定専用)。usage: ttrace.py 課題名の一部 ep [every]"""
import json, os, re, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
key, ep = _av[1], int(_av[2]); every = int(_av[3]) if len(_av) > 3 else 8
names = [l.strip() for l in open("work/evalcfg/t3_u40.txt") if l.strip() and not l.startswith("#")]
n = [x for x in names if key in x][0]; bp = Path("work/t3_u55") / f"{n}.bddl"; ip = Path("work/t3_u55_init") / f"{n}.pruned_init"
sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None); sc.reset(ep); T = M.Teacher()
RK = os.environ.get("RIM_KEYS", "bowl,plate").split(",")
if any(k in sc.obj for k in RK): T.rim = M.rim_of(sc); print("形", [np.round(v, 3) for v in M.rim_geometry(sc.env, sc.obj)], "指の軸", np.round(M.finger_axis(sc.env), 2))
sim = sc.env.sim; bid = sim.model.body_name2id(sc.obj + "_main") if sc.obj + "_main" in sim.model.body_names else None
print(n, "ep", ep, "物", sc.obj, "置き場", sc.region, "tgt", None if sc.tgt is None else np.round(sc.tgt, 3), "o0", np.round(sc.o0, 3), "手先", np.round(sc.eef(), 3))
q = sc.o.get(sc.obj + "_quat"); print("物の向き quat", None if q is None else np.round(q, 2), "縁", T.rim)
while sc.t < M.MAXS and not sc.done:
    e = sc.eef(); op = sc.op(); w = float(sc.o["robot0_gripper_qpos"][0]); a = T.act(e, op, sc.tgt, w, sc.o0)
    if sc.t % every == 0: print(f"t{sc.t:3d} 水平 {np.linalg.norm((e-op)[:2])*100:5.1f} 手-物 z {(e[2]-op[2])*100:+5.1f} 物の上がり {(op[2]-sc.o0[2])*100:+5.1f} 物の横ずれ {np.linalg.norm((op-sc.o0)[:2])*100:4.1f} 指 {w:.4f} 命令 {'閉' if a[6]>0 else '開'} 動き {np.round(a[:3],1)}" + ("" if sc.tgt is None else f" 置き場まで {np.linalg.norm((op-sc.tgt)[:2])*100:5.1f}"))
    if str(sc.t) in os.environ.get("SNAP", "").split(","):
        from PIL import Image
        im = np.concatenate([np.asarray(sc.o["agentview_image"], np.uint8)[::-1], np.asarray(sc.o["robot0_eye_in_hand_image"], np.uint8)[::-1]], 1); Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4)).save(os.environ.get("SNAP_DIR", ".") + f"/snap_{key[:28]}_{ep}_{sc.t}.png")
        print("  指 2 本", np.round(sc.o["robot0_gripper_qpos"], 4))
    sc.step(a)
print("結果 成功", sc.ok(), "done", sc.done, "衝突", {k: round(v, 3) for k, v in sc.disp.items() if v > 0.001}, "step", sc.t, "持ち上げ", round(sc.lift, 3))

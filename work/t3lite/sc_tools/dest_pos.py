#!/usr/bin/env python3
"""置き場が「物」(皿・椀など。bddl の goal が (On X Y) で Y が領域でない)の課題で、初期状態での Y と X の位置を書き出す(11/23・測定専用。状態は読むだけ)。
   LIBERO の On(物, 物) は「接触 + 中心どうしの水平距離 < 3cm」(base_object_states.check_ontop)。領域(±数 cm の箱)より狭いので、置く精度を別に測るため。
   usage: dest_pos.py <bddl の置き場> <init の置き場> <回数> <出力 json>"""
import sys, re, json, os
from pathlib import Path
import numpy as np, torch
from libero.libero.envs import OffScreenRenderEnv
bd, idir, n, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; R = {}
for bp in sorted(bd.glob("*.bddl")):
    text = bp.read_text(); gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
    if not gm or "region" in gm[0][1]: continue
    ip = idir / f"{bp.stem}.pruned_init"
    if not ip.exists(): continue
    inits = torch.load(ip, weights_only=False); env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=64, camera_widths=64); rows = []
    for ep in range(n):
        env.reset(); env.sim.set_state_from_flattened(np.asarray(inits[ep % len(inits)])); env.sim.forward()
        rows.append({nm: env.env.sim.data.body_xpos[env.env.obj_body_id[nm]].round(4).tolist() for pair in gm for nm in pair if nm in env.env.obj_body_id})
    env.close(); R[bp.stem] = {"goal": gm, "pos": rows}; print(bp.stem[:60], gm, rows[0], flush=True)
json.dump(R, open(out, "w"), ensure_ascii=False); print("DEST_DONE", len(R))

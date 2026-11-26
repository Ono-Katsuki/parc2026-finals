#!/usr/bin/env python3
"""★ 11/18 ノイズは正面の画にだけ掛かる(env_wrapper は agentview_image だけ)→ 始まりの手首の画に掴む物・置き先が写っているかを数える(sim・CPU)。
   usage: wrist_vis.py <何本おき> <出力 dir>   印 WRISTVIS_DONE"""
import sys, os, json, re, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm
from PIL import Image
st = int(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); rows = []
for bp in sorted(Path("work/t3_train").glob("*.bddl"))[::st]:
    try: sc = M.Scene(bp); sc.reset(0)
    except BaseException as e: print("  作れない", bp.stem[:60], type(e).__name__, flush=True); continue
    if not sc.obj: sc.env.close(); continue
    sim = sc.env.sim; o = sc.env.env._get_observations(force_update=True); im = np.asarray(o["robot0_eye_in_hand_image"]); h, w = im.shape[:2]; Mx = gcm(sim, "robot0_eye_in_hand", h, w)
    r = {"task": bp.stem, "eef": np.asarray(o["robot0_eef_pos"]).round(3).tolist()}
    for kk, vv in (("obj", sc.o0), ("tgt", sc.tgt)):
        if vv is None: continue
        c = Mx @ np.append(np.asarray(vv, np.float64), 1.0); z = float(c[2]); u, v = (c[0] / z, c[1] / z) if abs(z) > 1e-6 else (-1, -1)
        r[kk] = bool(z > 0 and 0 <= u < w and 0 <= v < h); r[kk + "_uv"] = [round(float(u), 1), round(float(v), 1)]; r[kk + "_d"] = round(float(np.linalg.norm(np.asarray(vv) - np.asarray(o["robot0_eef_pos"]))), 3)
    rows.append(r); Image.fromarray(im[::-1]).save(out / f"{bp.stem[:80]}.png"); sc.env.close()
    print(bp.stem[:60], r.get("obj"), r.get("tgt"), r["eef"], flush=True)
json.dump(rows, open(out / "rows.json", "w"))
n = len(rows); print("WRISTVIS_DONE 課題", n, "掴む物が写る", sum(bool(x.get("obj")) for x in rows), "置き先が写る", sum(bool(x.get("tgt")) for x in rows), "置き先あり", sum("tgt" in x for x in rows))

#!/usr/bin/env python3
"""★ 11/06 場面ごとの agentview 行列を sim から取る(ラベル作り専用。提出物には入れない)。world → (row, col) の行列。
   出力 work/t3lite/see_cams.json {場面: M}。場面 = KITCHEN_SCENE10 など(source の先頭)。"""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
for _p in (R, R / "work", FIN): sys.path.insert(0, str(_p))
os.environ.setdefault("MUJOCO_GL", "glfw")
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix
LB = Path(os.environ["PARC_LIBERO"]) / "libero/libero/bddl_files"
srcs = {json.loads(l)["src"] for f in ("train", "test") for l in open(f"work/t3lite/see_ds/{f}.jsonl")}
scene = lambda s: re.match(r"([A-Z_]+_SCENE\d+|[A-Z_]+)", s).group(1)
pick = {}
for s in sorted(srcs): pick.setdefault(scene(s), s)
print("場面", sorted(pick), flush=True)
out = {}
for sc, s in sorted(pick.items()):
    c = glob.glob(f"{LB}/**/{s}.bddl", recursive=True)
    if not c: print("★ bddl 無し", sc, s, flush=True); continue
    env = OffScreenRenderEnv(bddl_file_name=c[0], camera_heights=128, camera_widths=128); env.reset()
    out[sc] = get_camera_transform_matrix(env.sim, "agentview", 128, 128).tolist(); print(sc, np.round(env.sim.data.get_camera_xpos if False else out[sc][0], 2).tolist(), flush=True); env.close()
json.dump(out, open("work/t3lite/see_cams.json", "w")); print("SEE_CAMS_DONE", len(out), "/", len(pick))

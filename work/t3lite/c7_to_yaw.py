#!/usr/bin/env python3
"""★ 11/20 cam_gen7.py の全重ねの画(meta に yaw つき)→ 向きの網(yaw_net.py・fp_net.py)の学習の形 F(JPEG)/P(物の位置)/Y(物の yaw[度])/N(課題)の npz。
   物が画面の内(端 4px を除く・カメラの前)の画だけ。usage: c7_to_yaw.py <c7 の dir,...> <物の名前の正規表現> <出力.npz>"""
import sys, glob, json, re, io, numpy as np
from PIL import Image
F, P, Y, N = [], [], [], []; skip = 0
for d in sys.argv[1].split(","):
    for f in sorted(glob.glob(f"{d}/*.npz")):
        z = np.load(f, allow_pickle=True); me = json.loads(str(z["meta"])); n = me.get("obj_name") or ""
        if not re.search(sys.argv[2], n) or me.get("yaw") is None or "obj" not in me["world"]: continue
        rc = me["pix_rowcol"]["obj"]; H = z["image"].shape[0]
        if not (4 <= rc[0] < H - 4 and 4 <= rc[1] < H - 4 and me["pix_depth"]["obj"] > 0): skip += 1; continue
        b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(z["image"])).save(b, "JPEG", quality=95); F.append(np.frombuffer(b.getvalue(), np.uint8)); P.append(me["world"]["obj"]); Y.append(me["yaw"]); N.append(me["task"])
Fo = np.empty(len(F), object); Fo[:] = F
np.savez_compressed(sys.argv[3], F=Fo, P=np.asarray(P, np.float32), Y=np.asarray(Y, np.float32), N=np.asarray(N))
print(sys.argv[3], len(F), "枚(画面の外で外した", skip, ")| 課題", len(set(N)), "| yaw の幅", (float(np.min(Y)), float(np.max(Y))) if Y else None)

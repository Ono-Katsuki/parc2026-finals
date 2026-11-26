#!/usr/bin/env python3
"""★ 11/21 データの直し(什器の点の例): 画素の位置を world と本当のカメラ行列 cm から丸めずに計算し直した写しを作る。データ作り専用。
   もとの gt_fx*.py は robosuite の project_points_from_world_to_camera(整数の画素に丸める)を使っていた → 128 画素の画では 1 画素 ≈ 6.5mm、
   答えを本当のカメラで戻すと world と 中央 3.0mm・最大 10.6mm ずれていた(fx_gen7_check.py)。什器は A で 5mm 前後の精度が要る(11/14 の先生の表)。
   画・world・その他の欄はそのまま。もとの dir は触らない。
   cm が無いファイル(gt_fx・gt_fx2 = 摂動なし・既定の視点)は --cams の表(場面ごとの既定のカメラ行列 see_cams.json)で計算し、
   「計算し直した画素を丸めると、もとの整数の画素に一致する」ことを 1 枚ずつ確かめる。一致しないファイルは写さない(カメラが違う)。
   usage: fx_relabel_x.py <もとの dir> <写しの dir> [--cams work/t3lite/see_cams.json]   印 FXRELX_DONE"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True); n = 0; nocm = 0; bad = 0; mv = []
CAMS = json.load(open(sys.argv[sys.argv.index("--cams") + 1])) if "--cams" in sys.argv else None
for f in sorted(glob.glob(str(src / "*.npz"))):
    z = np.load(f, allow_pickle=True)
    m = json.loads(str(z["meta"])); old = m["pix_rowcol"]; pix = {}; dep = {}
    if "cm" in z.files: CM = z["cm"]
    elif CAMS is not None: CM = np.array(CAMS[re.search(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)", m["task"]).group(1)]); nocm += 1
    else: nocm += 1; continue
    for kk, p in m["world"].items():
        q = CM @ np.append(np.asarray(p, np.float64), 1.0); pix[kk] = [float(q[1] / q[2]), float(q[0] / q[2])]; dep[kk] = float(q[2])
    if any(abs(pix[kk][a] - old[kk][a]) > 0.501 for kk in ("obj",) for a in (0, 1) if kk in old and kk in pix): bad += 1; continue   # 丸めても もとの画素にならない = カメラが違う
    if "obj" in old and "obj" in pix: mv.append(float(np.hypot(pix["obj"][0] - old["obj"][0], pix["obj"][1] - old["obj"][1])))
    m["pix_rowcol_int"] = old; m["pix_rowcol"] = pix; m["pix_depth"] = dep
    np.savez_compressed(dst / Path(f).name, **{k: z[k] for k in z.files if k not in ("meta", "cm")}, cm=CM, meta=json.dumps(m)); n += 1
print(f"{src} → {dst}: {n} 枚(cm なし {nocm}・丸めが合わず写さない {bad})・A の画素の動き 中央 {np.median(mv) if mv else float('nan'):.2f} 最大 {max(mv) if mv else float('nan'):.2f} 画素")
print("FXRELX_DONE")

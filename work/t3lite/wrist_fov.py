#!/usr/bin/env python3
"""★ 11/19 開始姿勢の手首カメラの視野に 掴む物・置き先 が入るかを全課題で数える(ユーザーの指示)。
   根拠: LIBERO-plus のセンサーノイズ(ぼけ・霧)と視点の変化は正面カメラだけ(env_wrapper.py は agentview_image だけを書き換える)。手首の絵は全重ねでも鮮明。
   手首カメラの本当の行列で 物・置き先 を投影し、画面の内か(端から MARG 画素の余裕つきも)を残す。手を上げた場合(DZ[m] だけ真上へ)の視野も、カメラ位置をずらして同じ式で数える。
   usage: wrist_fov.py <出力 json> <分割 k/n> [init の本数=2]   env: WF_GLOB(既定 work/t3_train/*.bddl)   印 WFOV_DONE"""
import os, sys, json, glob, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm, project_points_from_world_to_camera as proj
k, n = [int(t) for t in _av[2].split("/")]; NE = int(_av[3]) if len(_av) > 3 else 2; res = []
CAM = "robot0_eye_in_hand"
for bp in sorted(glob.glob(os.environ.get("WF_GLOB", "work/t3_train/*.bddl")))[k::n]:
    bp = Path(bp)
    try: sc = M.Scene(bp)
    except BaseException as e: print("作れない", bp.stem[:60], type(e).__name__, flush=True); continue
    for ep in range(NE):
        try: sc.reset(ep)
        except BaseException as e: print("reset 失敗", bp.stem[:60], type(e).__name__, flush=True); break
        if not sc.obj or sc.o0 is None: continue
        sim = sc.env.sim; o = sc.env.env._get_observations(force_update=True); h, w = np.asarray(o[CAM + "_image"]).shape[:2]
        cid = sim.model.camera_name2id(CAM); row = {"task": bp.stem, "ep": ep, "obj": np.asarray(sc.o0).tolist(), "tgt": None if sc.tgt is None else np.asarray(sc.tgt).tolist(), "eef": np.asarray(sc.o["robot0_eef_pos"]).tolist(), "cam": sim.data.cam_xpos[cid].tolist()}
        Mx = gcm(sim, CAM, h, w)
        for dz in (0.0, 0.1, 0.2):   # 手を真上へ dz 上げたときの視野: 世界の点を −dz 下げて同じ行列で投影するのと同じ(向きは変えない)
            for kk in ("obj", "tgt"):
                if row[kk] is None: continue
                p = np.asarray(row[kk], np.float64) - np.array([0, 0, dz]); q = Mx @ np.append(p, 1.0); row[f"{kk}_pix_{int(dz * 100)}"] = [float(q[1] / q[2]), float(q[0] / q[2]), float(q[2])]   # ★ robosuite の proj は画面の端へ丸める(外でも 0/127 を返す)→ 丸めない (行, 列, 奥行き)。奥行き ≤ 0 はカメラの後ろ
        res.append(row)
    try: sc.env.close()
    except BaseException: pass
    json.dump(res, open(_av[1], "w")); print(bp.stem[:60], len(res), flush=True)
print("WFOV_DONE", len(res))

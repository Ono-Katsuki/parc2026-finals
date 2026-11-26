# cam_gen の姿勢の式が、_view_ つきの名前で作った本物の環境と一致するかの確かめ
import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "work/t3lite"); sys.path.insert(0, "work/teacher")
import cam_gen as G, teacher_x as TX
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm
from libero.libero.envs import OffScreenRenderEnv
bp = sorted(Path("work/t3_train").glob(sys.argv[1] + "*.bddl"))[0]; d = Path("/tmp/t3camgen"); d.mkdir(exist_ok=True); (d / bp.name).write_text(bp.read_text())
e0 = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128, camera_widths=128); e0.seed(0); e0.reset(); sim = e0.sim; cid = sim.model.camera_name2id("agentview"); p0 = sim.model.cam_pos[cid].copy(); q0 = sim.model.cam_quat[cid].copy()
for v in ["55_15_100_0_0", "0_0_162_0_0", "0_0_100_4_350", "320_0_100_0_0"]:
    e1 = TX.make_env(d / f"{bp.stem}_view_{v}_initstate_0.bddl"); e1.reset(); c1 = gcm(e1.sim, "agentview", 128, 128); i1 = e1.env._get_observations(force_update=True)["agentview_image"]; e1.close()
    p, q = G.pose(p0, q0, *[int(t) for t in v.split("_")]); sim.model.cam_pos[cid] = p; sim.model.cam_quat[cid] = q; sim.forward(); c2 = gcm(sim, "agentview", 128, 128)
    print(v, "行列の差", float(np.abs(c1 - c2).max()), "素との差", float(np.abs(c2 - gcm(e1.sim, "agentview", 128, 128)).max()) if False else "")

import os,glob,re,json,sys
os.environ.setdefault("MUJOCO_GL","glfw")
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix
seen={}
for bp in sorted(glob.glob("work/t3_u55/*.bddl"))+sorted(glob.glob("work/t3lite/gtr_bddl/*.bddl")):
    m=re.search(r"([A-Z_]+_SCENE\d+)",os.path.basename(bp)); 
    if not m: continue
    sc=re.sub(r"^[A-E]_","",m.group(1))
    if sc in seen: continue
    try:
        env=OffScreenRenderEnv(bddl_file_name=bp,camera_heights=128,camera_widths=128); o=env.reset()
        base=env.robots[0].base_pos if hasattr(env.robots[0],'base_pos') else env.sim.data.get_body_xpos("robot0_base")
        base=np.array(env.sim.data.get_body_xpos("robot0_base")); e=np.array(o["robot0_eef_pos"])
        cid=env.sim.model.camera_name2id("agentview"); cp=np.array(env.sim.data.cam_xpos[cid])
        seen[sc]=1; print(sc,"base",np.round(base,3),"eef",np.round(e,3),"cam",np.round(cp,3),"cam-base",np.round(cp-base,3),"eef-base",np.round(e-base,3),flush=True); env.close()
    except Exception as ex: print(sc,"ERR",ex)

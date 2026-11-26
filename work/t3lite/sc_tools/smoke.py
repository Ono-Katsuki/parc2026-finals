import os, sys, glob, numpy as np
from libero.libero.envs import OffScreenRenderEnv
for bp in sorted(glob.glob("/root/sim/pre/work/t3sub/offb_?/*.bddl"))[:1]:
    env = OffScreenRenderEnv(bddl_file_name=bp, camera_heights=256, camera_widths=256)
    obs = env.reset(); im = obs["agentview_image"]; print(os.path.basename(bp)[:50], im.shape, "平均", im.mean().round(2), "黒の割合", (im.max(-1) < 8).mean().round(3))
    from OpenGL import GL
    print("描画:", GL.glGetString(GL.GL_VENDOR), GL.glGetString(GL.GL_RENDERER)); env.close()

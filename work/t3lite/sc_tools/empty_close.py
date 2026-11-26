#!/usr/bin/env python3
"""空で閉じ切ったときの指幅(robot0_gripper_qpos[0])を測る(11/23・掛け金の下限をどこまで下げられるかの材料)。
   usage: empty_close.py <bddl>"""
import sys, numpy as np
from libero.libero.envs import OffScreenRenderEnv
env = OffScreenRenderEnv(bddl_file_name=sys.argv[1], camera_heights=64, camera_widths=64); env.seed(0); o = env.reset()
a = np.zeros(7); a[2] = .5; a[6] = -1
for _ in range(25): o, *_ = env.step(a)   # 上へ逃げて開く
w = []; a = np.zeros(7); a[6] = 1
for t in range(40):
    o, *_ = env.step(a); w.append(float(o["robot0_gripper_qpos"][0]) * 1000)
print("閉じる指令の後の指幅[mm]:", " ".join(f"{x:.2f}" for x in w))
a[6] = -1
for t in range(12): o, *_ = env.step(a)
a[6] = 1; a[2] = -.3; w = []
for t in range(30): o, *_ = env.step(a); w.append(float(o["robot0_gripper_qpos"][0]) * 1000)
print("動きながら閉じた指幅[mm]:", " ".join(f"{x:.2f}" for x in w))
env.close()

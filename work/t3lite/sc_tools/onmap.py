# 置いた位置と done の対応: 物を領域の中心 ± のマス目に置いて静止させ、done を見る
import sys, os, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
n = sys.argv[1]; bp = Path("work/t3lite/gtr_bddl") / f"{n}.bddl"; ip = Path("work/t3_gtr_init_h") / f"{n}.pruned_init"
sc = M.Scene(bp, torch.load(ip, weights_only=False)); sc.reset(0); env = sc.env; sim = env.sim; dim = env.robots[0].action_dim
sid = sim.model.site_name2id(sc.region); print(n[:60], "物", sc.obj, "領域", sc.region, "中心", np.round(sc.tgt, 3), "site 大きさ", np.round(sim.model.site_size[sid], 3), "物の最初", np.round(sc.o0, 3))
ad = sim.model.get_joint_qpos_addr(sc.obj + "_joint0")[0]; st0 = sim.get_state().flatten().copy()
# 机の上の高さ: 物を中心の 6cm 上から落として静止した高さ
G = [-.09, -.06, -.03, 0, .03, .06, .09]
for dy in G:
    row = []
    for dx in G:
        sim.set_state_from_flattened(st0); sim.forward(); q = sim.data.qpos
        q[ad:ad + 3] = [sc.tgt[0] + dx, sc.tgt[1] + dy, sc.tgt[2] + .06]; q[ad + 3:ad + 7] = [1, 0, 0, 0]; sim.forward()
        d = False
        for _ in range(25): o, _, d, _ = env.step(np.zeros(dim))
        p = np.asarray(o[sc.obj + "_pos"]); row.append("%s%+.0f" % ("○" if d else "×", (p[2] - sc.tgt[2]) * 100))
    print("  dy %+.0fcm:" % (dy * 100), " ".join(row))

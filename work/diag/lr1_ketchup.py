#!/usr/bin/env python3
"""10/30 夜 LIVING_ROOM_SCENE1(籠に 2 つ)が全 242 本で ketchup の衝突になる理由。
(a) 静止(行動 0)で ketchup が勝手に動くか (b) 一番進んだ記録を再生して、ketchup が 1mm 動いた step と手先・把持物からの距離。
usage: lr1_ketchup.py <記録の npz>..."""
import json, random, sys
import numpy as np
sys.path[:0] = ["/work/kit/work/teacher", "/work/kit", "/work/kit/work"]
from tv1_common import Envs
fs = sys.argv[1:]
metas = [json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in fs]
E = Envs([m["task_id"] for m in metas], "/work/tv1_wd_lr1")
for f, m in zip(fs, metas):
    tid = m["task_id"]; info, env, interest = E.make(tid)
    init = E.em.get_perturbed_init_states(info, E.PC(), 1)
    def reset():
        random.seed(42); np.random.seed(42)
        env.reset(); env.sim.set_state_from_flattened(init[0]); env.sim.forward()
        o = None
        for _ in range(10):
            o, _, _, _ = env.step(np.zeros(env.robots[0].action_dim))
        return o
    o = reset(); k0 = np.asarray(o["ketchup_1_pos"]).copy()
    mx = 0.0
    for t in range(60):
        o, _, _, _ = env.step(np.zeros(env.robots[0].action_dim)); mx = max(mx, float(np.abs(np.asarray(o["ketchup_1_pos"]) - k0).sum()))
    print(f"{tid[-40:]}: 静止 60 step で ketchup の変位 {mx*1000:.2f}mm", flush=True)
    o = reset(); k0 = np.asarray(o["ketchup_1_pos"]).copy(); acts = np.load(f, allow_pickle=True)["action_0"]
    objs = [k[:-4] for k in o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k]
    for t, a in enumerate(acts):
        o, _, done, _ = env.step(a)
        d = float(np.abs(np.asarray(o["ketchup_1_pos"]) - k0).sum())
        if d > 0.001:
            ee = np.asarray(o["robot0_eef_pos"]); kp = np.asarray(o["ketchup_1_pos"])
            near = sorted((float(np.linalg.norm(np.asarray(o[n + "_pos"]) - kp)), n) for n in objs if n != "ketchup_1")[:3]
            print(f"   再生: step {t} で ketchup が {d*1000:.1f}mm 動いた。手先との距離 {np.linalg.norm(ee-kp)*100:.1f}cm・"
                  f"グリッパ {'閉' if a[6] > 0 else '開'}・近い物 {[(n, round(x*100,1)) for x, n in near]}・ketchup の z {kp[2]:.3f}", flush=True)
            break
    else:
        print("   再生: ketchup は動かなかった", flush=True)
    env.close()

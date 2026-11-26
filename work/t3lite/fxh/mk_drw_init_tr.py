#!/usr/bin/env python3
"""★ 11/22 引き出しの中の椀の「学習用」の初期状態を作る(物差し work/t3_drw_init_h・work/t3_u55_init_h とは別の配置)。
   動機: 手首を回して縁をつまむ型(ry_patch.py)の向きと寄せを、学習した網が最初の絵から出す形にする。その網の学習の絵を全重ねで撮る(cam_gen7.py)ための配置が要る。
        物差しと同じ配置で学習すると物差しが「覚えた配置」になるので、物差しの椀の位置から 8mm 以上離れた配置だけを採る(課題は抜かず、初期状態で分ける)。
   作り方: 物差しの状態 0(椀が開いた引き出しの中)を元に、椀だけを引き出しの中の別の xy へ 2.5cm 上から落として落ち着かせる。
          採る条件(どれも外れたら捨てる): 落ち着いた高さが元の高さ ± 4mm(= 引き出しの底に載っている。壁・縁に載った物は高い)・傾き 3 度未満・
          落とした点からの水平のずれ 1.5cm 未満・評価と同じ入れ方(reset → 状態 → 0 行動 50 step)で 3mm 超動かない・ほかの物が 1mm 超動いていない。
   usage: mk_drw_init_tr.py <出力 dir> [課題あたりの状態の数=16] [種=0]   印 MK_DRW_INIT_TR_DONE"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); NS = int(_av[2]) if len(_av) > 2 else 16; rng = np.random.default_rng(int(_av[3]) if len(_av) > 3 else 0)
BD = Path("work/t3_train"); RUL = Path("work/t3_drw_init_h"); U = Path("work/t3_u55_init_h")
S1 = "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it"; S5 = "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"
S4 = "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet"; S10 = "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"
JOBS = [(f"A_{S1}", RUL), (f"C_{S1}", RUL), (f"E_{S1}", RUL), (f"A_{S5}", RUL), (f"E_{S5}", RUL), (f"A_{S10}", RUL), (f"A_{S4}", U)]   # (課題, 物差しの init の置き場)
for st, rd in JOBS:
    bp = BD / f"{st}.bddl"; ip = rd / f"{st}.pruned_init"
    if not bp.exists() or not ip.exists(): print("★ 無い", st[:60], bp.exists(), ip.exists()); continue
    env = TX.make_env(bp); env.reset(); m = env.sim.model; dim = env.robots[0].action_dim; n0 = len(np.asarray(env.sim.get_state().flatten()))
    ja = m.jnt_qposadr[m.joint_name2id("akita_black_bowl_1_joint0")]; rs = [np.asarray(s) for s in torch.load(ip, weights_only=False)]
    if len(rs[0]) != n0: print("★ 状態の長さが違う", st[:50], len(rs[0]), n0); env.close(); continue
    RP = []   # 物差しの椀の位置
    for s in rs: env.reset(); env.sim.set_state_from_flattened(s); env.sim.forward(); RP.append(env.sim.data.qpos[ja:ja + 3].copy())
    env.reset(); env.sim.set_state_from_flattened(rs[0]); env.sim.forward(); p0 = env.sim.data.qpos[ja:ja + 3].copy(); q0 = env.sim.data.qpos[ja + 3:ja + 7].copy()
    oj = [(m.jnt_qposadr[j], m.joint_id2name(j)) for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_qposadr[j] != ja]   # ほかの自由関節(物)
    R = []; why = {"高さ": 0, "傾き": 0, "ずれ": 0, "動く": 0, "ほかの物": 0, "物差しに近い": 0}; tried = 0
    while len(R) < NS and tried < NS * 25:
        tried += 1; xy = p0[:2] + rng.uniform([-0.055, -0.035], [0.055, 0.035])
        if min(float(np.linalg.norm(xy - p[:2])) for p in RP) < 0.008: why["物差しに近い"] += 1; continue
        env.reset(); env.sim.set_state_from_flattened(rs[0]); env.sim.forward(); o0 = {n: env.sim.data.qpos[a:a + 3].copy() for a, n in oj}
        env.sim.data.qpos[ja:ja + 3] = [xy[0], xy[1], p0[2] + 0.025]; env.sim.data.qpos[ja + 3:ja + 7] = q0; env.sim.data.qvel[:] = 0; env.sim.forward(); M.home_robot(env); env.sim.forward()
        for _ in range(40): env.step(np.zeros(dim))
        p1 = env.sim.data.qpos[ja:ja + 3].copy(); qq = env.sim.data.qpos[ja + 3:ja + 7].copy(); up = 1 - 2 * (qq[1] ** 2 + qq[2] ** 2)   # 椀の z 軸の上向きの成分(quat は w, x, y, z)
        if abs(p1[2] - p0[2]) > 0.004: why["高さ"] += 1; continue
        if up < np.cos(np.radians(3)): why["傾き"] += 1; continue
        if np.linalg.norm(p1[:2] - xy) > 0.015: why["ずれ"] += 1; continue
        if max([float(np.linalg.norm(env.sim.data.qpos[a:a + 3] - o0[n])) for a, n in oj] or [0.0]) > 0.001: why["ほかの物"] += 1; continue
        M.home_robot(env); env.sim.data.qvel[:] = 0; env.sim.forward(); keep = np.asarray(env.sim.get_state().flatten()).copy()
        env.reset(); env.sim.set_state_from_flattened(keep); env.sim.forward(); pa = env.sim.data.qpos[ja:ja + 3].copy(); dm = 0.0
        for _ in range(50): env.step(np.zeros(dim)); dm = max(dm, float(np.linalg.norm(env.sim.data.qpos[ja:ja + 3] - pa)))
        if dm > 0.003: why["動く"] += 1; continue
        R.append(keep)
    env.close()
    if R: torch.save(np.stack(R), out / f"{st}.pruned_init")
    xs = np.array([r[ja + 1:ja + 3] if False else r[1 + ja:1 + ja + 2] for r in R]) if R else np.zeros((0, 2))   # 状態の並びは [時刻, qpos..., qvel...]
    print(f"{st[:66]} 採った {len(R)} / 試した {tried} | 元の椀 {np.round(p0, 3)} | 椀の xy の幅 x {np.ptp(xs[:, 0]) * 100 if len(xs) else 0:.1f}cm y {np.ptp(xs[:, 1]) * 100 if len(xs) else 0:.1f}cm | 捨てた理由 {why}", flush=True)
print("MK_DRW_INIT_TR_DONE")

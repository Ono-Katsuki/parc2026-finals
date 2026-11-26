#!/usr/bin/env python3
"""★ 11/22 引き出しの椀の物差しを作り直す: u40 の init(10/19 の合成)は椀が開いた引き出しの「下」の天板(z 0.898)に置かれていた(init_probe.py で確認)。
   9/9 の init(work/t3_pool_init = 順方向の終了状態)は椀が引き出しの中(z 1.07)。それを腕だけホームへ戻して使う。同じ場面の C_/E_ は状態を写す(長さが同じときだけ)。
   元が無い課題(SCENE10 上段)は u40 の状態から椀だけを引き出しの中の高さへ上げて落ち着かせる。
   どの状態も、0 行動 10 step で椀が 1cm 超動かない・椀の z > 1.0(下段は > 0.93)を確かめ、外れた状態は入れない。
   usage: mk_drw_init.py <出力 dir> [状態の上限=6]   印 MK_DRW_INIT_DONE"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); NMAX = int(_av[2]) if len(_av) > 2 else 6; BD = Path("work/t3_train"); P = Path("work/t3_pool_init"); U = Path("work/t3_u55_init_h")
S1 = "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it"; S5 = "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"
S4 = "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet"; S10 = "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"
JOBS = [(f"A_{S1}", P / f"A_{S1}.pruned_init", None, 1.0), (f"C_{S1}", P / f"A_{S1}.pruned_init", None, 1.0), (f"E_{S1}", P / f"A_{S1}.pruned_init", None, 1.0),
        (f"A_{S5}", P / f"A_{S5}.pruned_init", None, 1.0), (f"E_{S5}", P / f"A_{S5}.pruned_init", None, 1.0),
        (f"A_{S10}", U / f"A_{S10}.pruned_init", 1.10, 1.0)]   # (課題, 元の init, 椀を上げる高さ or None, 椀の z の下限)。SCENE4 下段は u40 の init も元と同じ高さ(0.924)= 直す所が無いので作らない
OFF = [(-0.02, -0.150), (0.0, -0.140), (0.02, -0.150)]   # 上げるときの椀の xy(戸棚の x からのずれ・y)。SCENE1 の順方向の終わり(-0.028,-0.159)(0.017,-0.125) の範囲
for st, ip, lift, zmin in JOBS:
    bp = BD / f"{st}.bddl"
    if not bp.exists() or not ip.exists(): print("★ 無い", st[:60], bp.exists(), ip.exists()); continue
    env = TX.make_env(bp); env.reset(); m = env.sim.model; dim = env.robots[0].action_dim; n0 = len(np.asarray(env.sim.get_state().flatten())); R = []
    ja = m.jnt_qposadr[m.joint_name2id("akita_black_bowl_1_joint0")]
    cx = float(env.sim.data.body_xpos[m.body_name2id([n for n in m.body_names if n.endswith("cabinet_1_main")][0])][0])
    src = [np.asarray(s) for s in torch.load(ip, weights_only=False)[:NMAX]]
    for s, off in ([(s, None) for s in src] if lift is None else [(s, o) for s in src for o in OFF]):
        if len(s) != n0: print("  ★ 状態の長さが違う", st[:50], len(s), n0); break
        env.reset(); env.sim.set_state_from_flattened(s); env.sim.forward()
        if lift is not None:
            env.sim.data.qpos[ja:ja + 3] = [cx + off[0], off[1], lift]; env.sim.data.qvel[:] = 0; env.sim.forward(); M.home_robot(env); env.sim.forward()
            for _ in range(30): env.step(np.zeros(dim))
        M.home_robot(env); env.sim.data.qvel[:] = 0; env.sim.forward(); keep = np.asarray(env.sim.get_state().flatten()).copy()
        env.reset(); env.sim.set_state_from_flattened(keep); env.sim.forward(); p0 = env.sim.data.qpos[ja:ja + 3].copy(); dm = 0.0   # 評価と同じ入れ方(reset → 状態 → 0 行動)で 50 step 見る
        for _ in range(50): env.step(np.zeros(dim)); dm = max(dm, float(np.linalg.norm(env.sim.data.qpos[ja:ja + 3] - p0)))
        p1 = env.sim.data.qpos[ja:ja + 3].copy()
        if dm > 0.01 or p1[2] < zmin: print(f"  外す {st[:50]} 動き {dm * 100:.1f}cm 椀 {np.round(p1, 3)}"); continue
        R.append(keep)
    env.close()
    if R: torch.save(np.stack(R), out / f"{st}.pruned_init")
    print(st[:70], len(R), flush=True)
print("MK_DRW_INIT_DONE")

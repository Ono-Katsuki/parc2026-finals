#!/usr/bin/env python3
"""★ 11/20 init の腕だけホームへ戻した写しを作る(物の配置はそのまま)。根拠: 公式の配布 init は全部ホーム始まりだが、物差し u40 の init(work/t3_u55_init)は 67/79 で腕がホームでなく、
   視点の網がその画で 94% 外す(腕がホームなら 0%)= u40 全重ねの数字は公式に無い条件を含んでいた。
   状態を入れて home_robot した直後の状態を保存(step は進めない: 元の init に元から不安定な配置があり(引き出しの中の椀など・ホームへ戻さなくても飛ぶ)、進めると飛んだ後を保存してしまう)。
   その後 0 行動 5 step で物が 1cm 超動く状態は数えて知らせるだけ。
   usage: init_home.py <元の init dir> <出力 dir> [bddl dir=work/t3_train]   印 INIT_HOME_DONE"""
import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
src, out = Path(_av[1]), Path(_av[2]); out.mkdir(parents=True, exist_ok=True); BD = Path(_av[3] if len(_av) > 3 else "work/t3_train"); n = mv = 0
for ip in sorted(src.glob("*.pruned_init")):
    bp = BD / f"{ip.stem}.bddl"
    if not bp.exists(): print("bddl なし", ip.stem[:60]); continue
    env = TX.make_env(bp); env.reset(); dim = env.robots[0].action_dim; R = []
    jid = [env.sim.model.joint_name2id(j) for j in env.sim.model.joint_names if env.sim.model.jnt_type[env.sim.model.joint_name2id(j)] == 0]; adr = [env.sim.model.jnt_qposadr[j] for j in jid]
    for s in torch.load(ip, weights_only=False):
        env.reset(); env.sim.set_state_from_flattened(np.asarray(s)); env.sim.forward(); p0 = np.array([env.sim.data.qpos[a:a + 3].copy() for a in adr])
        M.home_robot(env); env.sim.forward(); R.append(np.asarray(env.sim.get_state().flatten()).copy()); n += 1
        for _ in range(5): env.step(np.zeros(dim))
        p1 = np.array([env.sim.data.qpos[a:a + 3].copy() for a in adr]); d = float(np.linalg.norm(p1 - p0, axis=1).max()) if len(adr) else 0.0; mv += d > 0.01
        if d > 0.01: print("  物が動いた", ip.stem[:60], f"{d * 100:.1f}cm", flush=True)
    env.close(); torch.save(np.stack(R), out / ip.name); print(ip.stem[:60], len(R), flush=True)
print("INIT_HOME_DONE", n, "物が 1cm 超動いた", mv)

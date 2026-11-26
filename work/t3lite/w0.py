"""11/14 測定: 公式の配布 init で、t=0(静止 10 step 後)の指の開きを数える。usage: w0.py [試行数]"""
import sys, os
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from pathlib import Path
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
F = Path.home() / "dev/PARC2026_final/compe/t3/assets"; N = int(_av[1]) if len(_av) > 1 else 20
for bp in sorted((F / "bddl_files/libero_t3").glob("*.bddl")):
    st = torch.load(F / "init_files/libero_t3" / f"{bp.stem}.pruned_init", weights_only=False); sc = M.Scene(bp, st); ws = []
    for ep in range(N): sc.reset(ep); ws.append(float(sc.o["robot0_gripper_qpos"][0]))
    ws = np.array(ws); print(bp.stem[:50], "init 数", len(st), "w<.03:", int((ws < .03).sum()), "/", N, "先頭 10:", np.round(ws[:10], 3), "生の init の指:", np.round(np.asarray(st)[:4, -30:][:, :0].shape, 3), flush=True)
    sc.env.close()

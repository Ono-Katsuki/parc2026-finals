#!/usr/bin/env python3
"""★ 11/11 ベンチ外(手本を作れた 78 課題)を提出サーバで通すための初期状態。mini_dagger.Scene の「順方向の終わり + ずらし」を
学習で使っていない種(既定 900001, 900002)で作り、静定後の状態を公式と同じ .pruned_init(ndarray)で書く。
usage: dump_gtr_init.py out_dir [種,種]   env: BDDL(既定 work/t3lite/gtr_bddl)"""
import os, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); eps = [int(x) for x in (_av[2] if len(_av) > 2 else "900001,900002").split(",")]
BD = Path(os.environ.get("BDDL", "work/t3lite/gtr_bddl")); n_ok = 0
_sh = [int(x) for x in os.environ.get("SHARD", "0/1").split("/")]   # ★ 11/11 並走用
for bp in sorted(BD.glob("*.bddl"))[_sh[0]::_sh[1]]:
    op = out / f"{bp.stem}.pruned_init"
    if op.exists(): n_ok += 1; continue
    try:
        sc = M.Scene(bp, None)
        if not sc.ends: print("終わりの状態なし", bp.stem[:70], flush=True); sc.env.close(); continue
        S = []
        for ep in eps: sc.reset(ep); S.append(np.asarray(sc.env.sim.get_state().flatten()).copy())
        sc.env.close()
    except BaseException as e_: print("環境失敗", bp.stem[:70], type(e_).__name__, flush=True); continue
    torch.save(np.stack(S), op); n_ok += 1; print("ok", bp.stem[:70], np.stack(S).shape, flush=True)
print("DUMP_DONE", n_ok, flush=True)

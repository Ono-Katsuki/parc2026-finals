#!/usr/bin/env python3
"""★ 11/14 什器だけの逆転を提出サーバで通すための初期状態。fx4 と同じ「順方向の終わりの状態 + ずらし」(Scene.reset(ep))を公式と同じ .pruned_init で書く。
   什器の位置そのものは env.reset() の乱数で決まるので、通しでは評価側の種の位置になる(状態には入らない)。
   usage: fx_dump_init.py out_dir [ep,ep,…]   終わりの印 FXDUMP_DONE"""
import sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import fx4 as F; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
M = F.M; out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); eps = [int(x) for x in (_av[2] if len(_av) > 2 else "0,1,2,3").split(",")]; n = 0
for stem in sorted(F.BENCH):
    sc = M.Scene(F.BD / (stem + ".bddl")); sc.ends = M.TX().end_states(F.BENCH[stem]["source"]); S = []
    for ep in eps: sc.reset(ep); S.append(np.asarray(sc.env.sim.get_state().flatten()).copy())
    sc.env.close(); torch.save(np.stack(S), out / f"{stem}.pruned_init"); n += 1; print("ok", stem[:60], np.stack(S).shape, flush=True)
print("FXDUMP_DONE", n, flush=True)

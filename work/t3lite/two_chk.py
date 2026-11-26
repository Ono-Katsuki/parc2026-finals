"""11/14 測定: 2 物体の bddl の出だしで、各目標の物と置き場の水平距離を見る。usage: two_chk.py <bddl の置き場> [試行…]"""
import sys, os, re
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np
from pathlib import Path
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
for bp in sorted(Path(_av[1]).glob("*.bddl")):
    sc = M.Scene(bp, None); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", sc.text[sc.text.find("(:goal"):])
    for ep in [int(x) for x in _av[2:]] or [1000]:
        sc.reset(ep); print(bp.stem[:40], ep, "ends", len(sc.ends), " ".join(f"{o[:14]} 物 {np.round(sc.o[o + '_pos'], 2)} 置き場 {np.round(sc.env.sim.data.get_site_xpos(r), 2)} 距離 {np.linalg.norm((sc.o[o + '_pos'] - sc.env.sim.data.get_site_xpos(r))[:2]) * 100:.0f}cm |" for o, r in gm), "done", sc.env.check_success() if hasattr(sc.env, "check_success") else "?", flush=True)
    sc.env.close()

import os, sys, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
B = json.load(open("work/t3lite/fx_bddl/BENCH.json"))
for stem in _av[1:]:
    sc = M.Scene(Path(f"work/t3lite/fx_bddl/{stem}.bddl")); sc.ends = M.TX().end_states(B[stem]["source"])
    for ep in range(3):
        sc.reset(ep); print(stem[2:50], ep, {k[:22]: np.round(v, 3).tolist() for k, v in sc.init.items()}, "注目物", sorted(sc.ooi))
    sc.env.close()

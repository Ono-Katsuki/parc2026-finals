import sys, json, re
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from pathlib import Path
F = Path.home() / "dev/PARC2026_final/compe/t3/assets"
bp = [b for b in sorted((F / "bddl_files/libero_t3").glob("*.bddl")) if "two_mugs" in b.stem][0]; ev = torch.load(F / "init_files/libero_t3" / f"{bp.stem}.pruned_init", weights_only=False)
sc = M.Scene(bp, ev); out = {}
for ep in range(10):
    sc.reset(ep); s = sc.env.sim; d = {}
    for i in range(s.model.nbody):
        n = s.model.body_id2name(i)
        if n and "mug" in n and n.endswith("main"): d[n] = np.round(s.data.body_xpos[i], 3).tolist()
    out[ep] = d; print(ep, d, flush=True)
json.dump(out, open(sys.argv[1], "w"))

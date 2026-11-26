"""★ 11/21 測定専用: fx_pts.points(写し)が fx4.points(元)と同じ答えを出すかを 12 課題 × 2 本で確かめる。シム 1 本・画像なしでよい。印 FXPTS_CHECK_DONE"""
import sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import fx4 as F; sys.argv = _av
import numpy as np, fx_pts as P
M = F.M; bad = n = 0
for stem in sorted(F.BENCH):
    sc = M.Scene(F.BD / (stem + ".bddl")); sc.ends = M.TX().end_states(F.BENCH[stem]["source"])
    for ep in (0, 1):
        sc.reset(ep); a = F.points(sc); b = P.points(sc.env.sim, sc.text); n += 1
        same = a[0] == b[0] and abs(a[3] - b[3]) < 1e-9 and all((x is None and y is None) or (x is not None and y is not None and np.allclose(x, y, atol=1e-12)) for x, y in ((a[1], b[1]), (a[2], b[2])))
        bad += not same; print(("同じ" if same else "★ 違う"), stem[:70], ep, "型", a[0], "A", None if a[1] is None else np.round(a[1], 3).tolist(), "yaw", round(a[3], 1), flush=True)
    sc.env.close()
print(f"FXPTS_CHECK_DONE {n} 本・違い {bad}", flush=True)

import sys, numpy as np
sys.path.insert(0, "work/t3lite"); _a = sys.argv; sys.argv = [_a[0]]; import fx4 as F; sys.argv = _a
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
M = F.M; stem = "F_KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet"
sc = M.Scene(F.BD / (stem + ".bddl")); sc.ends = M.TX().end_states(F.BENCH[stem]["source"])
for ep in range(10, 18):
    sc.reset(ep); m, A, B, yt = F.points(sc); o = sc.o
    print(ep, "A", np.round(A, 3), " ".join(f"{k[:-4][:18]} {np.round(np.asarray(o[k]) - A, 3)}" for k in o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k), flush=True)

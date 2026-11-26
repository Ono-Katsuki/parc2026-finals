import sys, numpy as np
sys.path.insert(0, "work/t3lite"); _a = sys.argv; sys.argv = [_a[0]]; import fx4 as F; sys.argv = _a
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
M = F.M
for stem in open(_a[1]).read().split():
    sc = M.Scene(F.BD / (stem + ".bddl")); sc.ends = M.TX().end_states(F.BENCH[stem]["source"]); P = []
    for ep in range(10):
        sc.reset(ep); m, A, B, yt = F.points(sc); P.append(np.r_[A, B, yt])
    P = np.array(P); print(stem[2:44].replace("KITCHEN_SCENE", "KS"), "終わりの状態", len(sc.ends), "A 平均", np.round(P[:, :3].mean(0), 3), "A 幅[mm]", np.round((P[:, :3].max(0) - P[:, :3].min(0)) * 1000, 1), "B 幅[mm]", np.round((P[:, 3:6].max(0) - P[:, 3:6].min(0)) * 1000, 1), "yaw", np.round(P[:, 6].mean(), 1), flush=True); sc.env.close()

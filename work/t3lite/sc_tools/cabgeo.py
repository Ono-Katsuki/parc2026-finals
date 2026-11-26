import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
n = sys.argv[1]; d = sys.argv[2]; bp = Path(sys.argv[3]) / f"{n}.bddl"; ip = Path(d) / f"{n}.pruned_init"
sc = M.Scene(bp, torch.load(ip, weights_only=False)); sc.reset(int(sys.argv[4]) if len(sys.argv) > 4 else 0); sim = sc.env.sim; m = sim.model
print(n[:50], "置き場", np.round(sc.tgt, 3), "物", np.round(sc.o0, 3), "手", np.round(sc.o["robot0_eef_pos"], 3))
for i in range(m.ngeom):
    nm = m.geom_id2name(i) or ""
    if "cabinet" in nm and m.geom_contype[i] + m.geom_conaffinity[i] > 0:
        p = sim.data.geom_xpos[i]; R = sim.data.geom_xmat[i].reshape(3, 3); h = np.abs(R @ m.geom_size[i]) if m.geom_type[i] == 6 else m.geom_size[i]
        lo, hi = p - h, p + h
        if lo[0] - .12 < sc.tgt[0] < hi[0] + .12 and lo[1] - .12 < sc.tgt[1] < hi[1] + .12: print("  近い geom", nm, "x %.2f〜%.2f y %.2f〜%.2f z %.2f〜%.2f" % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
for j in range(m.njnt):
    nm = m.joint_id2name(j) or ""
    if "cabinet" in nm and m.jnt_type[j] != 0: print("  関節", nm, "%.3f" % sim.data.qpos[m.jnt_qposadr[j]], "範囲", np.round(m.jnt_range[j], 2))

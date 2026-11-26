import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
st = _av[1]; env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); env.reset(); S = torch.load(f"work/t3_u55_train_init/{st}.pruned_init", weights_only=False)
env.sim.set_state_from_flattened(np.asarray(S[0])); env.sim.forward(); m = env.sim.model; d = env.sim.data
print("状態の数", len(S))
for b in range(m.nbody):
    n = m.body_id2name(b) or ""
    if "cabinet" in n or "bowl" in n: print(b, n, np.round(d.body_xpos[b], 3))
for g in range(m.ngeom):
    bn = m.body_id2name(m.geom_bodyid[g]) or ""
    if "cabinet" in bn and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
        p = d.geom_xpos[g]; e = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
        print(f"  {bn[-18:]:18s} {(m.geom_id2name(g) or '')[-5:]:5s} x {p[0]-e[0]:+.3f}〜{p[0]+e[0]:+.3f} y {p[1]-e[1]:+.3f}〜{p[1]+e[1]:+.3f} z {p[2]-e[2]:.3f}〜{p[2]+e[2]:.3f}")

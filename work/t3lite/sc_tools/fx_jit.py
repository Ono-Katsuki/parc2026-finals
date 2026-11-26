import sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/teacher"); import teacher_x as TX; sys.argv = _av
np.set_printoptions(precision=4, suppress=True)
for st, idir in ((_av[1], _av[2]),):
    env = TX.make_env(Path("work/t3_train") / f"{st}.bddl"); S = torch.load(f"{idir}/{st}.pruned_init", weights_only=False); dim = env.robots[0].action_dim
    for sd in range(8):
        env.seed(1000 + sd); env.reset(); m = env.sim.model; d = env.sim.data; env.sim.set_state_from_flattened(np.asarray(S[0])); env.sim.forward()
        cb = [b for b in range(m.nbody) if (m.body_id2name(b) or "").endswith(("cabinet_1_main", "cabinet_1", "cabinet_1_base"))]; bid = m.body_name2id("akita_black_bowl_1_main")
        ct = [b for b in range(m.nbody) if (m.body_id2name(b) or "").endswith(("cabinet_top", "cabinet_bottom"))]
        b0 = d.body_xpos[bid].copy()
        for _ in range(10): env.step(np.zeros(dim))
        d = env.sim.data
        print(sd, "戸棚", [(m.body_id2name(b)[-14:], np.round(d.body_xpos[b], 4).tolist()) for b in cb[:1]], "引き出し", [(m.body_id2name(b)[-10:], np.round(d.body_xpos[b][:2], 4).tolist()) for b in ct], "椀 前", np.round(b0, 4), "10 step 後", np.round(d.body_xpos[bid], 4), flush=True)
    env.close()

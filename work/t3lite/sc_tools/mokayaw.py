import sys, json, glob, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
res = {}
for tag in ["q13_g", "q13_u"]:
    for f in sorted(glob.glob(f"work/t3lite/mini27/{tag}_?.json")):
        for x in json.load(open(f)): res[(tag, x["task"], x["ep"])] = x
for tag, bd, idr in [("q13_g", "work/t3lite/gtr_bddl", "work/t3_gtr_init_h"), ("q13_u", "work/t3_u55", "work/t3_u55_init")]:
    for t in sorted({k[1] for k in res if k[0] == tag and "moka" in k[1]}):
        try: sc = M.Scene(Path(bd) / f"{t}.bddl", torch.load(Path(idr) / f"{t}.pruned_init", weights_only=False))
        except Exception as ex: print(t[:50], "読めない", str(ex)[:60]); continue
        for ep in (0, 1):
            sc.reset(ep); sim = sc.env.sim; nm = [n for n in sim.model.body_names if n.startswith("moka_pot") and n.endswith("_main")]
            out = []
            for n in nm:
                R = sim.data.body_xmat[sim.model.body_name2id(n)].reshape(3, 3); out.append("%s yaw %+4.0f°" % (n[:10], np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
            x = res[(tag, t, ep)]
            print(tag[-1], t[2:50], "ep", ep, "成功", int(x["success"]), "持上 %4.1f" % (x["lift"] * 100), " ".join(out), flush=True)

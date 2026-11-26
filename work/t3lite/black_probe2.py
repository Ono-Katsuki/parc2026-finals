#!/usr/bin/env python3
"""★ 11/18 黒 ⇔ 鏡面 > 0 かつ影なし、の確かめ。黒い変種で (1) 影を入れる (2) 鏡面を 0 に、をそれぞれ試す。 usage: black_probe2.py <bddl の stem の一部> <変種名の末尾>..."""
import sys, re, numpy as np
from pathlib import Path
_av = sys.argv; sys.argv = sys.argv[:1]; sys.path.insert(0, "work/t3lite"); import cam_gen as G; M = G.M
sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, _ = TX.vis_pool()
bp = [b for b in sorted(Path("work/t3_train").glob("*.bddl")) if _av[1] in b.stem][0]; txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1)).group(1); tmp = Path("/tmp/t3blackprobe"); tmp.mkdir(exist_ok=True)
def shot(sc): sc.env.sim.forward(); return round(float(np.asarray(sc.env.env._get_observations(force_update=True)["agentview_image"]).mean()), 1)
for suf in _av[2:]:
    q = [x for x in probs[fam] if x.endswith(suf)][0]; src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1)); sc = M.Scene(src, inits=None); sc.ends = []; sc.reset(1); md = sc.env.sim.model; r = {"そのまま": shot(sc)}
    sp = md.light_specular.copy(); md.light_castshadow[:] = 1; r["影を入れる"] = shot(sc); md.light_castshadow[:] = 0; md.light_specular[:] = 0; r["鏡面 0"] = shot(sc); md.light_specular[:] = sp * 0.01; r["鏡面 1/100"] = shot(sc); md.light_specular[:] = sp; r["戻す"] = shot(sc); print(suf, r, flush=True); sc.env.close()
print("BLACK2_DONE")

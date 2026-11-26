#!/usr/bin/env python3
"""★ 11/18 Mac が照明の変種を真っ黒に描く原因の調べ。1 課題で照明の変種を順に作り、明るさと光源の設定を並べる。黒い変種では影を切る・光源を既定に戻す、を試す。
   usage: black_probe.py <bddl の stem の一部> [変種の数=14]"""
import sys, os, re, json, numpy as np
from pathlib import Path
_av = sys.argv; sys.argv = sys.argv[:1]; sys.path.insert(0, "work/t3lite"); import cam_gen as G; M = G.M
sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, _ = TX.vis_pool()
bp = [b for b in sorted(Path("work/t3_train").glob("*.bddl")) if _av[1] in b.stem][0]; txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1)).group(1)
LL = sorted(x for x in probs[fam] if "light" in x.lower()); N = int(_av[2]) if len(_av) > 2 else 14; print(bp.stem[:70], fam, "照明の変種", len(LL), flush=True); tmp = Path("/tmp/t3blackprobe"); tmp.mkdir(exist_ok=True)
def shot(sc): sc.env.sim.forward(); return float(np.asarray(sc.env.env._get_observations(force_update=True)["agentview_image"]).mean())
for q in LL[::max(1, len(LL) // N)][:N]:
    src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1))
    try: sc = M.Scene(src, inits=None); sc.ends = []; sc.reset(1)
    except Exception as e: print("作れない", q, type(e).__name__, flush=True); continue
    md = sc.env.sim.model; b0 = shot(sc)
    info = dict(n=int(md.nlight), pos=np.round(md.light_pos, 2).tolist(), dir=np.round(md.light_dir, 2).tolist(), dif=np.round(md.light_diffuse, 2).tolist(), amb=np.round(md.light_ambient, 2).tolist(), spec=np.round(md.light_specular, 2).tolist(), shadow=md.light_castshadow.tolist(), head=[np.round(md.vis.headlight.ambient, 2).tolist(), np.round(md.vis.headlight.diffuse, 2).tolist(), int(md.vis.headlight.active)])
    ex = {}
    if b0 < 5:
        md.light_castshadow[:] = 0; ex["影なし"] = round(shot(sc), 1)
        md.vis.headlight.active = 1; md.vis.headlight.ambient[:] = .4; md.vis.headlight.diffuse[:] = .4; ex["+頭の灯"] = round(shot(sc), 1)
        md.light_diffuse[:] = np.clip(md.light_diffuse, 0, 1); md.light_ambient[:] = np.clip(md.light_ambient, 0, 1); md.light_specular[:] = np.clip(md.light_specular, 0, 1); ex["+値を 0〜1 に"] = round(shot(sc), 1)
    print(f"{'黒' if b0 < 5 else '  '} {b0:6.1f} {q[-45:]:45s} {json.dumps(info, ensure_ascii=False)} {ex}", flush=True); sc.env.close()
print("BLACK_DONE")

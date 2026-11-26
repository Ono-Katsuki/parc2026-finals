#!/usr/bin/env python3
"""★ 11/18 当て布(work/macfix.py)の確かめ。部屋ごとに 1 課題で照明の変種を等間隔に N 個作り、reset 直後の観測の明るさを数える。MACFIX=0 で当て布なしと比べられる。
   usage: black_probe3.py [N=40]   印 BLACK3_DONE"""
import sys, re, numpy as np
from pathlib import Path
_av = sys.argv; sys.argv = sys.argv[:1]; sys.path.insert(0, "work/t3lite"); import cam_gen as G; M = G.M
sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, _ = TX.vis_pool(); N = int(_av[1]) if len(_av) > 1 else 40; tmp = Path("/tmp/t3blackprobe"); tmp.mkdir(exist_ok=True)
for key in ("A_KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer", "A_LIVING_ROOM_SCENE5", "A_STUDY_SCENE1"):
    bp = [b for b in sorted(Path("work/t3_train").glob("*.bddl")) if key in b.stem][0]; txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1)).group(1)
    LL = sorted(x for x in probs[fam] if "light" in x.lower()); B = []; ng = 0
    for q in LL[::max(1, len(LL) // N)][:N]:
        src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1))
        try: sc = M.Scene(src, inits=None); sc.ends = []; sc.reset(1); B.append((float(np.asarray(sc.o["agentview_image"]).mean()), float(np.asarray(sc.o["robot0_eye_in_hand_image"]).mean()), q)); sc.env.close()
        except Exception as e: ng += 1
    b = np.array([x[0] for x in B]); w = np.array([x[1] for x in B]); print(f"{fam}: 照明の変種 {len(LL)} 中 {len(B)} 個(作れず {ng}) 正面 黒 {int((b < 5).sum())} 最小 {b.min():.1f} 中央 {np.median(b):.1f} / 手首 黒 {int((w < 5).sum())} 最小 {w.min():.1f}", [x[2][-28:] for x in B if x[0] < 5][:5], flush=True)
print("BLACK3_DONE")

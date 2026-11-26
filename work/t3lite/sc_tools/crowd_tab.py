#!/usr/bin/env python3
"""libero_90/10 の順方向 100 課題で、動かす物の「元の置き場(init の領域)」の中心から、ほかの物の init の領域の中心までの水平の距離を並べる(11/23)。
   逆向きの課題(T3)が「物を元の置き場へ戻す」形なら、これが着地のときの脇の物までの距離になる。bddl を読むだけ(sim は回さない)。
   usage: crowd_tab.py [-v]"""
import re, sys, glob, os
import numpy as np
B = os.path.expanduser("~/dev/LIBERO-plus/libero/libero/bddl_files/"); V = "-v" in sys.argv
fs = sorted(glob.glob(B + "libero_90/*.bddl")) + sorted(f for f in glob.glob(B + "libero_10/*.bddl") if re.match(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_[a-z_]+\.bddl$", os.path.basename(f)))
rows = []
for f in fs:
    t = open(f).read(); nm = os.path.basename(f)[:-5]
    reg = {}
    for m in re.finditer(r"\((\w+)\s*\(:target (\w+)\)\s*\(:ranges \(\s*\(([-\d.e ]+)\)", t):
        x0, y0, x1, y1 = [float(v) for v in m.group(3).split()]; reg[m.group(2) + "_" + m.group(1)] = ((x0 + x1) / 2, (y0 + y1) / 2, m.group(2))
    init = re.search(r"\(:init(.*?)\(:goal", t, re.S).group(1); goal = re.search(r"\(:goal(.*)", t, re.S).group(1)
    pos = {o: reg[r] for o, r in re.findall(r"\(On (\w+) (\w+)\)", init) if r in reg}
    ooi = re.search(r"\(:obj_of_interest(.*?)\)", t, re.S).group(1).split()
    mv = [o for o in re.findall(r"\((?:On|In) (\w+) ", goal) if o in pos]
    for o in mv:
        p = pos[o]; ds = sorted((float(np.hypot(p[0] - q[0], p[1] - q[1])) * 100, k) for k, q in pos.items() if k != o and q[2] == p[2])
        dn = [(d, k) for d, k in ds if k not in ooi]   # 順方向の関心物(= 逆向きでも除外と見る)を除いた脇の物
        rows.append((nm, o, ds[0] if ds else (99, "-"), dn[0] if dn else (99, "-"), len([1 for d, k in dn if d < 12])))
d = np.array([r[3][0] for r in rows])
print(f"順方向 {len(fs)} 課題・動かす物 {len(rows)} | 元の置き場の中心 → いちばん近い脇の物(関心物を除く)の置き場の中心: 中央 {np.median(d):.1f}cm | 8cm 未満 {int((d < 8).sum())}・10cm 未満 {int((d < 10).sum())}・12cm 未満 {int((d < 12).sum())}・15cm 未満 {int((d < 15).sum())}")
for r in sorted(rows, key=lambda r: r[3][0]):
    if V or r[3][0] < 13: print(f"  {r[3][0]:5.1f}cm {r[3][1]:26s} | 12cm 未満の脇 {r[4]} | {r[0][:70]} ({r[1]})")

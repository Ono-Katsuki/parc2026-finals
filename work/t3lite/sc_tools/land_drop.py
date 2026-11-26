#!/usr/bin/env python3
"""測定専用(着地を「当たる前に離す」にしたら支えは動くか): 記録済みの軌跡のうち「指を閉じたまま全速で降りながら終わった回」(終わりの行動 dz < −.9・指 = 閉じ)の
   終わり k step の行動を捨て、その場で指を開いて止まる行動([0,0,0,0,0,0,−1])を M step 足す。ほかの回はそのまま写す。
   usage: land_drop.py <元の tj> <先の tj> <k> [M=40]"""
import sys, os, numpy as np
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); M = int(sys.argv[4]) if len(sys.argv) > 4 else 40
os.makedirs(dst, exist_ok=True); n = 0
for f in sorted(os.listdir(src)):
    if not f.endswith(".npz"): continue
    z = np.load(os.path.join(src, f), allow_pickle=True); T = z["traj"]; a = T[-1, 14:21]
    if len(T) < 300 and a[2] < -.9 and a[6] > 0:
        r2 = T[-1].copy(); r2[14:20] = 0; r2[20] = -1
        T = np.concatenate([T[:len(T) - k], np.asarray([r2] * M)])[:300]; n += 1
    np.savez(os.path.join(dst, f), traj=T, meta=z["meta"])
print("離す形にした回", n, dst)

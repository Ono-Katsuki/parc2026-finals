#!/usr/bin/env python3
"""測定専用(着地の速さ → 支えの動きの用量反応): 記録済みの軌跡のうち「指を閉じたまま全速で降りながら終わった回」(終わりの行動 dz < −.9・指 = 閉じ)の
   終わり N step の行動を、並進・回転を 1/k にして k 回ずつに引き伸ばし、同じ遅い降下を M step 足す。ほかの回はそのまま写す。
   usage: land_stretch.py <元の tj> <先の tj> <k> [N=8] [M=24]"""
import sys, os, numpy as np
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 8; M = int(sys.argv[5]) if len(sys.argv) > 5 else 24
os.makedirs(dst, exist_ok=True); n = 0
for f in sorted(os.listdir(src)):
    if not f.endswith(".npz"): continue
    z = np.load(os.path.join(src, f), allow_pickle=True); T = z["traj"]; a = T[-1, 14:21]
    if len(T) < 300 and a[2] < -.9 and a[6] > 0:
        j = len(T) - N
        while j > 1 and T[j - 1, 16] < -.9 and T[j - 1, 20] > 0 and len(T) - j < N: j -= 1
        tail = []
        for r in T[j:]:
            r2 = r.copy(); r2[14:20] = r[14:20] / k; tail += [r2] * k
        r2 = T[-1].copy(); r2[14:20] = T[-1, 14:20] / k; tail += [r2] * M
        T = np.concatenate([T[:j], np.asarray(tail)])[:300]; n += 1
    np.savez(os.path.join(dst, f), traj=T, meta=z["meta"])
print("引き伸ばした回", n, dst)

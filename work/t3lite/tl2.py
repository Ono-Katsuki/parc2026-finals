#!/usr/bin/env python3
"""★ 11/22 軌跡(PARC_T3_TRAJ の npz)から 1 本ごとの時間割を出す: 指の指令が切り替わった step・その時の手先の高さ・区間ごとの移動距離と「ほぼ止まっている」step 数。
   usage: tl2.py <軌跡の dir> [課題名の一部]"""
import glob, sys, numpy as np
D = sys.argv[1]; K = sys.argv[2] if len(sys.argv) > 2 else ""
for f in sorted(glob.glob(D + "/*.npz")):
    if K not in f: continue
    t = np.load(f, allow_pickle=True)["traj"]; p = t[:, :3]; g = t[:, -1]; v = np.linalg.norm(np.diff(p, axis=0), axis=1); sw = [0] + [i for i in range(1, len(g)) if g[i] != g[i - 1]] + [len(g)]
    seg = " ".join(f"[{'閉' if g[a] > 0 else '開'} {a}-{b} 長 {b - a} 動 {v[a:b - 1].sum() * 100:.0f}cm 止 {(v[a:b - 1] < .001).sum()} z {p[a, 2]:.2f}→{p[b - 1, 2]:.2f}]" for a, b in zip(sw[:-1], sw[1:]))
    print(f.split("/")[-1][-12:-4], len(t), seg)

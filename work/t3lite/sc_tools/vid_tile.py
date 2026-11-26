#!/usr/bin/env python3
"""動画から指定の step の絵を横に並べて 1 枚にする。usage: vid_tile.py <mp4> <出力 png> <t,t,t,...>"""
import sys, cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); T = [int(v) for v in sys.argv[3].split(",")]; F = []
for t in T:
    t = min(t, n - 1); cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, f = cap.read()
    if not ok: continue
    f = cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_NEAREST) if f.shape[0] < 200 else f
    cv2.putText(f, str(t), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); F.append(f)
R = [np.concatenate(F[i:i + 4], 1) for i in range(0, len(F), 4)]; w = max(r.shape[1] for r in R); R = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in R]
cv2.imwrite(sys.argv[2], np.concatenate(R, 0)); print(n, "枚", F[0].shape)

#!/usr/bin/env python3
"""★ 11/22 評価の動画(eval_t3_policy.py --video-dir の mp4)から等間隔に N コマ抜いて 1 枚に並べる(見るだけ)。
   usage: vid_sheet.py <mp4> <出力 png> [コマ数=8] [始まり=0] [終わり=全長]"""
import sys, cv2, numpy as np
c = cv2.VideoCapture(sys.argv[1]); F = []
while True:
    ok, f = c.read()
    if not ok: break
    F.append(f)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8; a = int(sys.argv[4]) if len(sys.argv) > 4 else 0; b = int(sys.argv[5]) if len(sys.argv) > 5 else len(F)
b = min(b, len(F)); ix = np.linspace(a, b - 1, n).astype(int); T = []
for i in ix:
    f = F[i].copy(); cv2.putText(f, str(i), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); T.append(f)
rows = [np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)]
w = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(sys.argv[2], np.vstack(rows)); print(len(F), "コマ →", sys.argv[2])

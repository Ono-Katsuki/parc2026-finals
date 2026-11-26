#!/usr/bin/env python3
"""★ 11/18 T1/T2 の学習プールに真っ黒な画(Mac の描画の不具合: 影なしで下向きでない光源)が混じっていないかの走査。
   npz の front_k / wrist_k は「4 バイトの長さ + JPEG」の並び。各エピソードの先頭と末尾の画を復号し、明るさの平均 5 未満を黒とする。
   usage: black_scan.py <出力 csv> <dir>...   行 = ファイル,エピソード,正面の先頭,正面の末尾,手首の先頭   印 BLACKSCAN_DONE"""
import sys, glob, io, struct, numpy as np
from PIL import Image
def fl(b):
    o = 0; first = last = None
    while o + 4 <= len(b):
        n = struct.unpack("<I", b[o:o + 4])[0]; 
        if first is None: first = (o + 4, n)
        last = (o + 4, n); o += 4 + n
    return [float(np.asarray(Image.open(io.BytesIO(b[s:s + n]))).mean()) for s, n in (first, last)] if first else [-1, -1]
fo = open(sys.argv[1], "w")
for d in sys.argv[2:]:
    for f in sorted(glob.glob(d + "/**/*.npz", recursive=True)):
        try:
            z = np.load(f, allow_pickle=True)
            for k in z.files:
                if k.startswith("front_"):
                    a = fl(z[k].tobytes()); w = fl(z["wrist_" + k[6:]].tobytes())[0] if "wrist_" + k[6:] in z.files else -1; fo.write(f"{f},{k[6:]},{a[0]:.1f},{a[1]:.1f},{w:.1f}\n")
        except Exception as e: fo.write(f"{f},ERR,{type(e).__name__},,\n")
    fo.flush()
print("BLACKSCAN_DONE")

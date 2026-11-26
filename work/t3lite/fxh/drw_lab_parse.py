#!/usr/bin/env python3
"""★ 11/22 引き出しの椀の掃引(fxh/drw_lab/*.out = drw_sweep.py の出力)を読む: d ごとに「側 × 椀のずれ」の帯の成功数と、「手は中心の側」の決まりでの合計。行の読み落としは assert で止める。usage: drw_lab_parse.py"""
import re, glob, sys, collections, numpy as np
rx = re.compile(r"\s+#(\d+) 側 ([+-]\d) d ([\d.]+) \| 椀のずれ\(中心から・指の向き\) ([+-][\d.]+)cm \| 止まり ([\d.-]+)cm.*閉じる間の椀 \[\s*([\d.-]+)\s+([\d.-]+)\s*\] 持ち上がり ([\d.-]+)cm ほか ([\d.]+)mm (\d+) step (✔|✗)")
for f in sorted(glob.glob("work/t3lite/fxh/drw_lab/*.out")):
    T = []
    for l in open(f):
        m = rx.match(l)
        if m: T.append((int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7]), float(m[8]), float(m[9]), m[11] == "✔"))
    if not T: continue
    nm = f.split("/")[-1]; nm = nm[:18] + nm[-8:-4]; nl = sum(1 for l in open(f) if ("✔" in l or "✗" in l)); assert nl == len(T), (nl, len(T)); print("==", nm, len(T), "回")
    ej = sum(1 for t in T if abs(t[5]) > 20 or abs(t[6]) > 20); print("   閉じる間に椀が 20cm 超飛んだ回", ej, "| ほかの物 1mm 超", sum(1 for t in T if t[8] > 1.0), "| 止まりが狙いより 6mm 超高い", sum(1 for t in T if t[4] > 4.3))
    B = [(-9, -3), (-3, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 9)]
    for d in sorted({t[2] for t in T}):
        row = []
        for lo, hi in B:
            v = [t[9] for t in T if t[2] == d and lo <= t[1] * t[3] < hi]; row.append("%d/%d" % (sum(v), len(v)) if v else " - ")
        print("   d %.1f | 側×ずれ(− = 手が中心の側) %s" % (d, "  ".join("[%+d,%+d) %s" % (lo, hi, r) for (lo, hi), r in zip(B, row))))
    # 規則: 手を中心の側へ(ずれの絶対値が band 未満は +1)
    for band in (0.0, 0.5, 1.0):
        for d in sorted({t[2] for t in T}):
            byk = collections.defaultdict(dict)
            for t in T:
                if t[2] == d: byk[t[0]][t[1]] = (t[3], t[9])
            ok = n = 0
            for k, v in byk.items():
                if len(v) < 2: continue
                off = v[1][0]   # 側 +1 の回のずれ(回ごとに戸棚が揺れるので側ごとに違う)
                sd = (-1 if off > 0 else 1) if abs(off) >= band else 1
                n += 1; ok += v[sd][1]
            print("   規則(帯 %.1fcm) d %.1f: %d/%d" % (band, d, ok, n), end=" |")
        print()

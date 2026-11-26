#!/usr/bin/env python3
"""引き出しの椀の掃引(drw_sweep.py の出力)で、側の決まり(手は引き出しの中心の側)どおりの行だけを取り、失敗した状態を並べる。
   usage: lab_fail.py <d cm> <出力の glob>"""
import re, glob, sys
rx = re.compile(r"\s+#(\d+) 側 ([+-]\d) d ([\d.]+) \| 椀のずれ\(中心から・指の向き\) ([+-][\d.]+)cm \| 止まり ([\d.-]+)cm.*閉じる間の椀 \[\s*([\d.-]+)\s+([\d.-]+)\s*\] 持ち上がり ([\d.-]+)cm ほか ([\d.]+)mm (\d+) step (✔|✗)")
D = sys.argv[1] if len(sys.argv) > 1 else "2.6"; G = sys.argv[2] if len(sys.argv) > 2 else "work/t3lite/fxh/drw_lab/*__p0.out"; tot = [0, 0]
for f in sorted(glob.glob(G)):
    ok = {}; info = {}
    for l in open(f):
        m = rx.match(l)
        if not m or m.group(3) != D: continue
        k, sd, off = int(m.group(1)), int(m.group(2)), float(m.group(4))
        if sd * off < 0 or (off == 0 and sd > 0): ok[k] = m.group(11) == "✔"; info[k] = (sd, off, float(m.group(5)), float(m.group(8)), float(m.group(9)))
    bad = [k for k in sorted(ok) if not ok[k]]; tot[0] += sum(ok.values()); tot[1] += len(ok)
    print(f.split("/")[-1][:22], f"d {D}: {sum(ok.values())}/{len(ok)} 失敗 " + " ".join(f"#{k}(側{info[k][0]:+d} ずれ{info[k][1]:+.1f} 止{info[k][2]:.1f} 上{info[k][3]:.1f} 他{info[k][4]:.0f}mm)" for k in bad))
print("合計", tot)

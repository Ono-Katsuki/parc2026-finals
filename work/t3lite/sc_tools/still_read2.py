#!/usr/bin/env python3
"""still_all2.sh の出力(1 課題 2 状態)を読み、状態ごとに 1mm 超動く物を「関心の物 / 関心の外」に分けて並べる。
   usage: still_read2.py <still_u951_2.out>"""
import sys, re, ast
from pathlib import Path
T = K = None; n = 0; bad = []; own_n = []
for l in open(sys.argv[1]):
    if l.startswith("=="): K, T = l[3:].strip().split(" ", 1); continue
    if l.startswith("#"):
        n += 1; st = l[1:l.index(" ")]; d = ast.literal_eval(l[l.index("{"):]); tx = Path(f"work/t3sub/g17_u40_{K}/{T}.bddl").read_text(); mo = re.search(r"\(:obj_of_interest(.*?)\)", tx, re.S); ooi = set(mo.group(1).split()) if mo else set()
        big = {k: (round(v[0], 1), v[1]) for k, v in d.items() if v[0] > 1.0 and k not in ooi}; own = {k: (round(v[0], 1), v[1]) for k, v in d.items() if v[0] > 1.0 and k in ooi}
        if big or own: print(f"組{K} 状態{st}", T[:26], "…", T[-40:], "| 外", big, "| 関心", own)
        if big: bad.append((K, T, st))
        if own: own_n.append((K, T, st))
    elif "Error" in l: print(K, (T or "")[:70], l.strip()[:140])
print("状態", n, "・関心の外が動く", len(bad), "・関心の物が動く", len(own_n))

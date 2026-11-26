#!/usr/bin/env python3
"""still_all.sh の出力を読み、obj_of_interest 以外で 1mm 超動く物のある課題(= 方策と無関係に衝突になる)を並べる。"""
import sys, re, ast
from pathlib import Path
T = None; K = None; n = 0; bad = []
for l in open(sys.argv[1]):
    if l.startswith("=="): K, T = l[3:].strip().split(" ", 1); continue
    if l.startswith("#"):
        n += 1; d = ast.literal_eval(l[l.index("{"):]); tx = Path(f"work/t3sub/g17_u40_{K}/{T}.bddl").read_text(); mo = re.search(r"\(:obj_of_interest(.*?)\)", tx, re.S); ooi = set(mo.group(1).split()) if mo else set()
        big = {k: v for k, v in d.items() if v[0] > 1.0 and k not in ooi}; own = {k: v for k, v in d.items() if v[0] > 1.0 and k in ooi}
        if big or own: print(K, T[:24], T[-44:], "| 関心の外で動く", big, "| 関心の物", own)
        if big: bad.append((K, T))
    elif "Error" in l: print(K, T[:60], l.strip()[:120])
print("課題", n, "・方策と無関係に衝突になる課題", len(bad))

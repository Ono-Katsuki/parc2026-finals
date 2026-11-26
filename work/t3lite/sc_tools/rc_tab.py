#!/usr/bin/env python3
"""rc_patch.py を入れた版の記録(dbg.jsonl)から、回ごとに: 縁の補正 rc が働いた step 数・最初に閉じた step・そのときの rc[mm]・網の読み s の最後の値。usage: rc_tab.py <dbg.jsonl>"""
import json, sys
R = [json.loads(l) for l in open(sys.argv[1])]; E = []; cur = []
for r in R:
    if r["t"] == 1 and cur: E.append(cur); cur = []
    cur.append(r)
if cur: E.append(cur)
for i, e in enumerate(E):
    fc = next((r for r in e if r["g"] > 0), None); last = e[-1]; nv = sum(1 for r in e if r.get("rcv") and r["rcv"][1] > 0)
    print(f"ep{i:2d} {e[0]['ins'][:34]:34s} step {len(e):3d} 補正の step {last.get('rcn', 0):3d} valid と出た step {nv:3d} | 最初の閉じ t {fc['t'] if fc else -1:3d} rc {1000 * (fc.get('rc', 0) if fc else 0):+6.1f}mm r0y {1000 * fc['r0'][1] if fc else 0:+6.1f} | 終わりの rc {1000 * last.get('rc', 0):+6.1f}")

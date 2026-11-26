#!/usr/bin/env python3
"""★ 11/22 測定専用の書き出し(dbg jsonl)と結果 json を本ごとに突き合わせ、最初の見当(掴む点 r0 = 手先からの相対)と本当の物の位置(obj0)のずれを出す。
   usage: dbg_err.py <fxh の名前の頭 例 rq_kzs15fdcgdbg_c951> [課題名の一部]   出力: 本ごとに 成否・ずれ xy cm・dz cm・最初に閉じた step と高さ"""
import json, sys, glob, numpy as np
H = "work/t3lite/fxh/" + sys.argv[1]; K = sys.argv[2] if len(sys.argv) > 2 else ""
for k in (0, 1):
    try: R = json.load(open(f"{H}_{k}.json")); D = [json.loads(l) for l in open(f"{H}_{k}.dbg.jsonl")]
    except FileNotFoundError: continue
    E = []
    for d in D:
        if not E or d["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(d)
    if len(E) != len(R): print("★ 本数が合わない", k, len(E), len(R)); continue
    for r, e in zip(R, E):
        if K not in r["task"] or "obj0" not in r: continue
        a = e[0]; t = np.array(r["obj0"]) - np.array(a["e"][:3]); p = np.array(a["r0"][:3]); c = next((d for d in e if d["g"] > 0), None)
        print(f'{r["task"][-40:]}#{r["ep"]} {"ok" if r["done"] and not r["collided"] else "衝" if r["collided"] else "--"} s{r["steps"]:3d} ずれxy {100 * np.linalg.norm(t[:2] - p[:2]):5.1f}cm (dx {100 * (p[0] - t[0]):+5.1f} dy {100 * (p[1] - t[1]):+5.1f}) dz {100 * (p[2] - t[2]):+5.1f} 閉じ t{c["t"] if c else -1} z{c["e"][2] if c else 0:.2f} 物z{r["obj0"][2]:.2f} 聞き直し {e[-1]["nrq"]} {r["cond"][:30]}')

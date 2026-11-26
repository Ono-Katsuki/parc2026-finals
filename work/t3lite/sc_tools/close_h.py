#!/usr/bin/env python3
"""初めて閉じる指令のときの手の高さ(手 − 物の見当・手 − 本当の物 obj0)を回ごとに出す(11/23・通しの json + dbg だけ)。
   usage: close_h.py <版> <組_k …> [課題の一部の正規表現]"""
import json, sys, re
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = sys.argv[1:]; ver = a[0]; pat = None
if len(a) > 2 and not re.fullmatch(r"[a-z]+951_\d", a[-1]): pat = re.compile(a[-1]); a = a[:-1]
for sk in a[1:]:
    E = []; c = []; pt = 1e9
    for l in open(P + "rq_%s_%s.dbg.jsonl" % (ver, sk)):
        r = json.loads(l)
        if r["t"] < pt and c: E.append(c); c = []
        c.append(r); pt = r["t"]
    E.append(c); J = json.load(open(P + "rq_%s_%s.json" % (ver, sk)))
    for j, e in zip(J, E):
        if pat and not pat.search(j["task"]): continue
        i = next((i for i, d in enumerate(e) if d["g"] > 0), None)
        if i is None: print("%s %-52s ep%d %s 閉じず" % (sk, j["task"][:52], j["ep"], "done" if j["done"] else "----")); continue
        d = e[i]
        print("%s %-52s ep%d %s%s %3d | 初閉じ t%3d 手−見当z %+5.1f 手−本当z %+5.1f 水平 %4.1fcm | 閉じ %d 回" % (sk, j["task"][:52], j["ep"], "done" if j["done"] else "----", "衝" if j["collided"] else "  ", j["steps"], d["t"], -d["r0"][2] * 100, (d["e"][2] - j["obj0"][2]) * 100, np.hypot(d["r0"][0], d["r0"][1]) * 100, sum(1 for x, y in zip(e, e[1:]) if x["g"] <= 0 < y["g"]) + 1))

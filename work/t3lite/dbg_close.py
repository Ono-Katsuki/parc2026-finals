#!/usr/bin/env python3
"""★ 11/22 最初に閉じた瞬間の手先と物の位置の差(本当の位置 obj0 と比べる)と、持ち上がったかを本ごとに並べる(測定専用)。
usage: dbg_close.py <fxh/rq_<版>_<組>_<k>>… [--kw 文字]"""
import json, sys, numpy as np
a = sys.argv[1:]; kw = None
if "--kw" in a: i = a.index("--kw"); kw = a[i + 1]; a = a[:i] + a[i + 2:]
for base in a:
    R = json.load(open(base + ".json")); E = []
    for l in open(base + ".dbg.jsonl"):
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    for r, e in zip(R, E):
        if kw and kw not in r["task"]: continue
        o = r.get("obj0"); c = [x for x in e if x["g"] > 0.5 and x["nrq"] == 0]
        ok = r["done"] and not r["collided"]; lift = r["obj_lift_max"] or 0
        if o is None or not c: print(("成" if ok else "×"), r["task"][:44].ljust(44), r["ep"], "閉じず/位置なし", r["steps"]); continue
        x = c[0]; d = np.array(x["e"]) - np.array(o)
        print(("成" if ok else "×"), r["task"][:44].ljust(44), r["ep"], "t", str(x["t"]).rjust(3), "水平 %4.1fcm 高さ %+5.1fcm" % (100 * np.hypot(d[0], d[1]), 100 * d[2]), "持ち上げ %4.1fcm" % (100 * lift), "step", r["steps"], "閉じた回数", sum(1 for i in range(1, len(e)) if e[i]["g"] > 0.5 and e[i - 1]["g"] <= 0.5))

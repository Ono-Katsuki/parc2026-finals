#!/usr/bin/env python3
"""脇の物(公式の決め: 動かす物と元の支えは除外)の動きの最大[mm]を、1mm 未満も含めて並べる(11/23・「あと少しで衝突」の余裕を見る)。
   usage: by_margin.py <版> <組_k …> [--cmp <比べる版>] [-v]"""
import json, sys, re
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; W = "/Users/USER/dev/PARC2026_pre/work/t3sub/"
BD = {"off951": "offb", "c951": "cs", "u951": "g17_u40", "d951": "drw"}
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; C = None
if "--cmp" in sys.argv: C = sys.argv[sys.argv.index("--cmp") + 1]; a = [x for x in a if x != C]
SUF = r"_(top_side|contain_region|top_region|bottom_region|middle_region|heating_region|cook_region|left_contain_region|right_contain_region|back_contain_region|front_contain_region).*$"
def load(ver, sk):
    s, k = sk.rsplit("_", 1); out = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); txt = open(W + f"{BD[s]}_{k}/" + r["task"] + ".bddl").read()
        init = re.search(r"\(:init(.*?)\(:goal", txt, re.S).group(1); goal = re.search(r"\(:goal(.*)", txt, re.S).group(1)
        tg = re.findall(r"\((?:On|In) (\S+) ", goal); sup = set()
        for t in tg:
            for m in re.findall(r"\((?:On|In) %s (\S+?)\)" % re.escape(t), init): sup.add(re.sub(SUF, "", m))
        ser = dict(r.get("ser") or {}); ser.update(r.get("oser") or {})
        by = {n: np.array(v) * 1000 for n, v in ser.items() if n not in tg and n not in sup}
        if not by: out[(sk, r["task"], r["ep"])] = (r, None, 0.0, 0); continue
        nm = max(by, key=lambda n: by[n].max()); v = by[nm]
        out[(sk, r["task"], r["ep"])] = (r, nm, float(v.max()), int(np.argmax(v > .5 * v.max())))
    return out
A = {}; B = {}
for sk in a[1:]:
    A.update(load(a[0], sk))
    if C: B.update(load(C, sk))
for nm, X in ((a[0], A),) + (((C, B),) if C else ()):
    d = np.array([x[2] for x in X.values() if x[0]["done"]])
    print(f"{nm}: done {len(d)} 本 | 脇の動きの最大[mm] 中央 {np.median(d):.2f}・75% {np.percentile(d, 75):.2f}・90% {np.percentile(d, 90):.2f} | > 0.3mm {int((d > .3).sum())}・> 0.5mm {int((d > .5).sum())}・> 1mm {int((d > 1).sum())}")
if V:
    for k, x in A.items():
        y = B.get(k) if C else None
        if x[2] > .3 or (y and y[2] > .3):
            s = f"  {k[0]} {k[1][:50]:50s} ep{k[2]} " + ("done" if x[0]["done"] else "----") + f" {x[0]['steps']:3d} {str(x[1])[:28]:28s} {x[2]:6.2f}mm t={x[3]}"
            if y: s += "  ‖ " + ("done" if y[0]["done"] else "----") + f" {y[0]['steps']:3d} {str(y[1])[:28]:28s} {y[2]:6.2f}mm t={y[3]}"
            print(s)

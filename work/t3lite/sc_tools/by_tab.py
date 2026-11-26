#!/usr/bin/env python3
"""公式の決め(動かす物と「元の支え」は衝突の判定から除外。配布 4 課題は全部この形)で、脇の物(bystander)が動いた回を並べる(11/23)。
   再生の記録 rp_<版>_<組_k>.jsonl を読む(sim は回さない)。元の支え = bddl の :init で (On/In 動かす物 X) の X。
   段: 閉じ(初めて指が閉じる前後)/ 運び(物が 3cm 上がっている)/ 着地(上がった後・指を開く前に物が 3cm 未満へ降りた)/ 離した後
   usage: by_tab.py <版> <組_k …> [-v] [--thr mm(既定 1.0)]"""
import json, sys, re, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; W = "/Users/USER/dev/PARC2026_pre/work/t3sub/"
BD = {"off951": "offb", "c951": "cs", "u951": "g17_u40", "d951": "drw"}
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; thr = 1.0
if "--thr" in sys.argv: thr = float(sys.argv[sys.argv.index("--thr") + 1]); a = [x for x in a if x != sys.argv[sys.argv.index("--thr") + 1]]
ver = a[0]; tot = {}; rows = []
SUF = r"_(top_side|contain_region|top_region|bottom_region|middle_region|heating_region|cook_region|left_contain_region|right_contain_region|back_contain_region|front_contain_region).*$"
for sk in a[1:]:
    s, k = sk.rsplit("_", 1)
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); bp = W + f"{BD[s]}_{k}/" + r["task"] + ".bddl"; txt = open(bp).read()
        init = re.search(r"\(:init(.*?)\(:goal", txt, re.S).group(1); goal = re.search(r"\(:goal(.*)", txt, re.S).group(1)
        tg = re.findall(r"\((?:On|In) (\S+) ", goal); sup = set()
        for t in tg:
            for m in re.findall(r"\((?:On|In) %s (\S+?)\)" % re.escape(t), init): sup.add(re.sub(SUF, "", m))
        allser = dict(r.get("ser") or {}); allser.update(r.get("oser") or {})
        by = {n: np.array(v) * 1000 for n, v in allser.items() if n not in tg and n not in sup}
        gw = np.array(r["gw"]); op = np.array(r["op"]); lift = op[:, 2] - op[0, 2]; n = len(gw)
        tot["全部"] = tot.get("全部", 0) + 1; tot["done"] = tot.get("done", 0) + bool(r["done"])
        hit = {nm: v for nm, v in by.items() if v.max() > thr}
        if not hit: continue
        tot["脇が動いた"] = tot.get("脇が動いた", 0) + 1; tot["脇が動いた done"] = tot.get("脇が動いた done", 0) + bool(r["done"])
        for nm, v in hit.items():
            t0 = int(np.argmax(v > thr)); up = np.where(lift > .03)[0]
            if len(up) == 0 or t0 < up[0]: st = "閉じ・持ち上げ前"
            else:
                rel = [t for t in range(up[0], n) if gw[t] > .03]   # 上げた後に指が開いた step
                if rel and t0 >= rel[0]: st = "離した後"
                elif lift[t0] > .03: st = "運び"
                else: st = "着地"
            cs = sorted([(tt, kk) for kk, tt in (r.get("con") or {}).items() if kk.startswith(nm + "|") and isinstance(tt, int)])
            who = [f"{kk.split('|')[1]}@{tt}" for tt, kk in cs if tt > 0 and "table" not in kk.split("|")[1]][:4]
            tot["段: " + st] = tot.get("段: " + st, 0) + 1
            rows.append((sk, r["task"][:52], r["ep"], "done" if r["done"] else "----", r["steps"], nm, f"{v.max():.1f}mm", f"t={t0}", st, "触れた相手", who, "関心物" if nm in (r.get("oser") or {}) else "脇"))
print(ver, " ".join(a[1:]), f"| しきい {thr}mm |", " / ".join(f"{k} {v}" for k, v in tot.items()))
if V:
    for r in rows: print("  ", *r)

#!/usr/bin/env python3
"""着地のとき、運んでいる物が脇の物(公式の決めで除外にならない物)にどれだけ近づくかを、再生の記録 rp_<版>_<組_k>.jsonl から数える(sim は回さない・11/23)。
   物の原点どうしの水平の距離: 終わり(置いた所)/ 低いあいだ(上げた後、終わりの高さ +5cm より下)の最小 / 運びの全体の最小とそのときの高さの差。
   usage: land_clear.py <版> <組_k …> [-v] [--near cm(既定 12)]"""
import json, sys, re
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; W = "/Users/USER/dev/PARC2026_pre/work/t3sub/"
BD = {"off951": "offb", "c951": "cs", "u951": "g17_u40", "d951": "drw"}
a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; near = 12.0
if "--near" in sys.argv: near = float(sys.argv[sys.argv.index("--near") + 1]); a = [x for x in a if x != sys.argv[sys.argv.index("--near") + 1]]
ver = a[0]; rows = []
SUF = r"_(top_side|contain_region|top_region|bottom_region|middle_region|heating_region|cook_region|left_contain_region|right_contain_region|back_contain_region|front_contain_region).*$"
for sk in a[1:]:
    s, k = sk.rsplit("_", 1)
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l)
        if not r["done"]: continue
        txt = open(W + f"{BD[s]}_{k}/" + r["task"] + ".bddl").read()
        init = re.search(r"\(:init(.*?)\(:goal", txt, re.S).group(1); goal = re.search(r"\(:goal(.*)", txt, re.S).group(1)
        tg = re.findall(r"\((?:On|In) (\S+) ", goal); sup = set()
        for t in tg:
            for m in re.findall(r"\((?:On|In) %s (\S+?)\)" % re.escape(t), init): sup.add(re.sub(SUF, "", m))
        if len(tg) != 1: continue   # 2 つ運ぶ課題は op が 1 つ目だけなので外す
        op = np.array(r["op"]); lift = op[:, 2] - op[0, 2]; up = np.where(lift > .03)[0]
        if len(up) == 0: continue
        zr = op[-1, 2]; low = [t for t in range(up[0], len(op)) if op[t, 2] < zr + .05 and np.hypot(*(op[t, :2] - op[0, :2])) > .08]
        allser = dict(r.get("ser") or {}); allser.update(r.get("oser") or {})
        for nm, p0 in (r.get("init") or {}).items():
            if nm in tg or nm in sup: continue
            p0 = np.array(p0); d = np.hypot(*(op[:, :2] - p0[:2]).T); dfin = d[-1]; dlow = min(d[t] for t in low) if low else dfin
            tc = int(up[0] + np.argmin(d[up[0]:])); mv = float(np.max(allser.get(nm) or [0.0])) * 1000
            rows.append((sk, r["task"][:50], r["ep"], r["steps"], nm, dfin * 100, dlow * 100, d[tc] * 100, (op[tc, 2] - p0[2]) * 100, mv, bool(r["collided"])))
R = [x for x in rows]
ep = {}
for x in R: ep.setdefault((x[0], x[1], x[2]), []).append(x)
E = [min(v, key=lambda x: x[6]) for v in ep.values()]   # 回ごとに、低いあいだに一番近い脇の物
fin = np.array([x[5] for x in E]); low = np.array([x[6] for x in E])
print(ver, " ".join(a[1:]), f"| done で 1 つ運ぶ回 {len(E)} | いちばん近い脇の物まで(原点どうし): 終わり 中央 {np.median(fin):.1f}cm・低いあいだの最小 中央 {np.median(low):.1f}cm")
for th in (8, 10, 12, 15): print(f"   低いあいだ {th}cm 未満: {int((low < th).sum())} 回(うち脇が 1mm 超動いた {sum(1 for x in E if x[6] < th and x[9] > 1)}・0.2mm 超 {sum(1 for x in E if x[6] < th and x[9] > .2)})")
print("   低いあいだの最小が終わりより 2cm 以上近い(= 斜めに降りて脇をかすめる形):", int((fin - low > 2).sum()), "回")
if V:
    for x in sorted(E, key=lambda x: x[6]):
        if x[6] < near: print(f"   {x[0]} {x[1]} ep{x[2]} {x[3]:3d} | {x[4]:28s} 終わり {x[5]:5.1f}cm 低いあいだ {x[6]:5.1f}cm | 運びの最小 {x[7]:5.1f}cm(高さの差 {x[8]:+5.1f}cm) | 脇の動き {x[9]:.2f}mm {'衝突(手元の決め)' if x[10] else ''}")

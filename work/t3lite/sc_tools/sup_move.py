#!/usr/bin/env python3
"""取り出し元の支え(bddl の :init で (On/In 動かす物 X) の X。動く物のときだけ)が、いつ・どれだけ動いたか(11/23)。
   段: 閉じる前(手が寄る間)/ 閉じ(指が閉じ始めてから物が 5mm 上がるまで)/ 持ち上げ(5mm〜3cm)/ その後
   usage: sup_move.py <版> <組_k …> [--cmp <比べる版>] [-v]"""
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
        sp = {n: np.array(ser[n]) * 1000 for n in sup if n in ser}
        if not sp: continue
        nm = max(sp, key=lambda n: sp[n].max()); v = sp[nm]; gw = np.array(r["gw"]); op = np.array(r["op"]); lift = op[:, 2] - op[0, 2]; n = min(len(v), len(gw), len(lift))
        _o = np.where(gw[:n] > .0395)[0]; _t = int(_o[0]) if len(_o) else 0; cl = np.where(gw[_t:n] < .039)[0]; tc = _t + int(cl[0]) if len(cl) else n - 1   # 閉じ始め = 開き切ったあと初めて .039 を切る step(指は半開き .020 から始まり、まず開く)
        u5 = np.where(lift[:n] > .005)[0]; t5 = int(u5[0]) if len(u5) else n - 1; u3 = np.where(lift[:n] > .03)[0]; t3 = int(u3[0]) if len(u3) else n - 1
        g = lambda t: float(v[min(max(t, 0), n - 1)])
        out[(sk, r["task"], r["ep"])] = dict(r=r, nm=nm, mx=float(v[:n].max()), pre=g(tc - 1), cl=g(t5), up=g(t3), tc=tc, t5=t5, t3=t3)
    return out
A = {}; B = {}
for sk in a[1:]:
    A.update(load(a[0], sk))
    if C: B.update(load(C, sk))
for nm, X in ((a[0], A),) + (((C, B),) if C else ()):
    D = [x for x in X.values() if x["r"]["done"]]
    if not D: print(nm, "done 0"); continue
    f = lambda k: np.array([x[k] for x in D])
    print(f"{nm}: 動く支えのある回 {len(X)} 本・done {len(D)} | 支えの動き[mm] 閉じる前まで 中央 {np.median(f('pre')):.2f}(>1mm {int((f('pre') > 1).sum())})・5mm 上がるまで {np.median(f('cl')):.2f}(>1mm {int((f('cl') > 1).sum())})・3cm 上がるまで {np.median(f('up')):.2f}(>1mm {int((f('up') > 1).sum())})・全部 {np.median(f('mx')):.2f}(>1mm {int((f('mx') > 1).sum())}・0.5〜2mm {int(((f('mx') > .5) & (f('mx') < 2)).sum())})")
if V:
    for k, x in A.items():
        y = B.get(k) if C else None
        s = f"  {k[0]} {k[1][:46]:46s} ep{k[2]} " + ("done" if x["r"]["done"] else "----") + f" {x['r']['steps']:3d} {x['nm'][:22]:22s} 前 {x['pre']:5.2f} 閉 {x['cl']:5.2f} 上 {x['up']:5.2f} 全 {x['mx']:6.2f}"
        if y: s += "  ‖ " + ("done" if y["r"]["done"] else "----") + f" {y['r']['steps']:3d} 前 {y['pre']:5.2f} 閉 {y['cl']:5.2f} 上 {y['up']:5.2f} 全 {y['mx']:6.2f}"
        print(s)

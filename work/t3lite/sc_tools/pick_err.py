#!/usr/bin/env python3
"""掴む所の見当(手 + r0)が、本当の物の位置(通しの結果 json の obj0)からどれだけ外れていたかを、上がった回 / 上がらなかった回で分ける(11/23)。
   読む時刻: 始め(t 最小の行)と、初めて閉じる指令の 1 つ前の行(閉じなかった回は、手が見当へ一番寄った行)。手がその見当へ寄れたか(手 − 見当の最小)も出す。
   usage: pick_err.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; R = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for j, E in zip(J, eps):
        o = j.get("obj0")
        if o is None: continue
        o = np.array(o); up = (j.get("obj_lift_max") or 0) > .03; d0 = E[0]; p0 = np.array(d0["e"]) + np.array(d0["r0"])
        cl = [i for i in range(1, len(E)) if E[i]["g"] > 0 and E[i - 1]["g"] <= 0]
        if cl: dc = E[cl[0] - 1]
        else: dc = min(E, key=lambda d: np.linalg.norm(d["r0"]))
        pc = np.array(dc["e"]) + np.array(dc["r0"]); hm = min(np.linalg.norm(np.array(d["r0"])[:2]) for d in E if not d["held"]) if any(not d["held"] for d in E) else -1
        R.append(dict(sk=sk, task=j["task"], ep=j["ep"], done=j["done"], up=up, e0=float(np.linalg.norm((p0 - o)[:2])), z0=float(p0[2] - o[2]), ec=float(np.linalg.norm((pc - o)[:2])), zc=float(pc[2] - o[2]), tc=dc["t"], ncl=len(cl), hm=float(hm), nrq=E[-1]["nrq"], em=j.get("ee_to_obj_min") or 9))
f = lambda L, k: (f"中央 {100 * np.median([x[k] for x in L]):.1f}・90% {100 * np.percentile([x[k] for x in L], 90):.1f}" if L else "—")
for nm, L in (("上がった", [x for x in R if x["up"]]), ("上がらず", [x for x in R if not x["up"] and not x["done"]])):
    print(f"{ver} {nm} {len(L)} 本 | 見当の水平の誤差[cm] 始め {f(L, 'e0')} / 閉じる直前 {f(L, 'ec')} | 5cm 超(閉じる直前) {sum(1 for x in L if x['ec'] > .05)} 本・10cm 超 {sum(1 for x in L if x['ec'] > .10)} 本 | 手 − 見当(水平)の最小 {f(L, 'hm')}")
N = [x for x in R if not x["up"] and not x["done"]]
print("  上がらずの内訳: 見当が 5cm 超外れ", sum(1 for x in N if x["ec"] > .05), "/ 見当は 5cm 以内だが手が 3cm まで寄らず", sum(1 for x in N if x["ec"] <= .05 and x["hm"] > .03), "/ 見当は 5cm 以内・手も寄った", sum(1 for x in N if x["ec"] <= .05 and x["hm"] <= .03))
if V:
    for x in sorted(N, key=lambda x: (x["sk"], x["task"], x["ep"])):
        print(f"   {x['sk']} {x['task'][:50]:50s} ep{x['ep']} 見当の誤差 始め {100 * x['e0']:5.1f}(高さ {100 * x['z0']:+5.1f}) 閉じる直前 t={x['tc']} {100 * x['ec']:5.1f}(高さ {100 * x['zc']:+5.1f}) | 手 − 見当 最小 {100 * x['hm']:5.1f} 手 − 物 最小 {100 * x['em']:5.1f} 閉じ {x['ncl']} 聞き直し {x['nrq']}")

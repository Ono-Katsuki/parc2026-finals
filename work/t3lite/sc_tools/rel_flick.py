#!/usr/bin/env python3
"""離しの指令のちらつきを数える(11/23・サーバの記録 dbg だけ。sim は回さない)。
   ちらつき = 上げた(手が掴んだ高さから 3cm 超)あと初めて指の指令が開く(g < 0)になり、その後 6 step 以内にまた閉じる(g > 0)へ戻った回。
   その後「指がまだ閉じている(w < .03)のに持っていない」と読み、物の見当(r0)が 5cm 超飛んで掴み直しに入ったか(付け直し)も出す。
   根拠の回: c951:1 中央の椀 → 卓 ep1(t=126〜130。lf が 0 をまたぐたびに物の見当の出どころが 補正器 ↔ 掴んだ時の差 で入れ替わり、高さが 1.3cm 揺れて指令が反転)。
   usage: rel_flick.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; T = [0, 0, 0, 0]
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    n = fl = rl = 0; ok = [0, 0]
    for i, E in enumerate(eps):
        j = J[i] if i < len(J) else {}; zg = None; up = False; rel = None
        for k, d in enumerate(E):
            if not d["held"] and d["w"] > .03: zg = None; up = False
            elif d["held"]:
                if zg is None: zg = d["e"][2]
                if d["e"][2] - zg > .03: up = True
                if up and d["g"] < 0: rel = k; break
        if rel is None: continue
        n += 1; back = [k for k in range(rel + 1, min(rel + 7, len(E))) if E[k]["g"] > 0]
        if not back: continue
        fl += 1; re = None
        for k in range(rel + 1, min(rel + 12, len(E) - 1)):
            if not E[k]["held"] and E[k]["w"] < .03 and float(np.linalg.norm(np.array(E[k]["r0"]) - np.array(E[rel]["r0"]))) > .05: re = k; break
        rl += re is not None; s = bool(j.get("done")) and not j.get("collided"); ok[0] += s; ok[1] += 1
        if V:
            R = range(rel, min(rel + 6, len(E))); gs = " ".join("%+.1f" % E[k]["g"] for k in R); ls = " ".join("%+.1f" % E[k]["lf"] for k in R); st = ("done" if j.get("done") else "----") + ("衝" if j.get("collided") else "  ")
            print("  %s %-52s ep%s %s %3d | 離し t=%d g %s lf %s w %.4f" % (sk, str(j.get("task"))[:52], j.get("ep"), st, j.get("steps"), E[rel]["t"], gs, ls, E[rel]["w"]) + ((" → 付け直し t=%d" % E[re]["t"]) if re is not None else ""))
    print(f"{ver} {sk}: {len(eps)} 本・上げて離した {n}・ちらつき {fl}(うち付け直し {rl})・ちらついた回の公式の成功 {ok[0]}/{ok[1]}")
    T[0] += n; T[1] += fl; T[2] += rl; T[3] += len(eps)
print(f"{ver} 合計: {T[3]} 本・上げて離した {T[0]}・ちらつき {T[1]}・付け直し {T[2]}")

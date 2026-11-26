#!/usr/bin/env python3
"""「持っていた → 指が閉じたまま(幅 < .03)『持っていない』に落ちる → 指を開き切らないうちにまた『持っている』」の回を数える(11/23・dbg だけ)。
   この並びのとき、サーバは『持っていない』の step に「物 − 手」(self.off)を付け直す(policy_server.py「if not held: … self.off = oh - e」)。
   付け直しの前後で r0(物 − 手)が何 cm 跳んだか・その回の成否を並べる。直し(付け直さない)で変わるのはこの回だけ。
   usage: relatch_tab.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; tot = [0, 0, 0, 0]
for sk in a[1:]:
    J = json.load(open(P + "rq_%s_%s.json" % (ver, sk))); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + "rq_%s_%s.dbg.jsonl" % (ver, sk)):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for i, E in enumerate(eps):
        j = J[i]; hs = False; ev = []; pend = None; last = None
        for k, d in enumerate(E):
            w = d["w"]; h = d["held"]
            if h and w < .03:
                if pend is not None: ev.append((pend, d["t"], float(np.linalg.norm(np.array(d["r0"]) - np.array(last))) * 100)); pend = None
                hs = True; last = d["r0"]
            elif w >= .03: hs = False; pend = None
            elif hs and not h and pend is None: pend = d["t"]
        ok = j["done"] and not j["collided"]; tot[0] += 1; tot[1] += ok
        big = [e for e in ev if e[2] > 3]
        if big: tot[2] += 1; tot[3] += ok
        if ev and (V or big): print("%s %-52s ep%d %s %3d | 付け直し %d 回・3cm 超 %d 回: %s" % (sk, j["task"][:52], j["ep"], "o" if ok else "x", j["steps"], len(ev), len(big), " ".join("t=%d→%d %.1fcm" % e for e in (big or ev)[:6])))
print("%s 合計 %d 本(成功 %d)| 3cm 超の付け直しのあとまた持った回 %d 本(成功 %d)" % (ver, tot[0], tot[1], tot[2], tot[3]))

#!/usr/bin/env python3
"""done にならなかった回を、再生(rp)から「上がらず / 持ったまま 300 / 上げて離したのに done でない」に分ける(11/23)。
   離した回は、置き場(tgt0)までの水平距離(離した直後・終わり・始め)と終わりの高さを出す。
   usage: fail_tab.py <版> <組_k …> [-v]"""
import json, sys
import numpy as np
from collections import Counter
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; n = 0; C = Counter(); rows = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); R = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); R[(r["task"], r["ep"])] = r
    for j in J:
        if j["done"]: continue
        n += 1; r = R.get((j["task"], j["ep"]))
        if r is None: C["再生なし"] += 1; continue
        op = np.array(r["op"]); gw = np.array(r["gw"]); lift = op[:, 2] - op[0, 2]; up = np.where(lift > .03)[0]
        if len(up) == 0: C["上がらず"] += 1; continue
        rel = [t for t in range(up[0], len(gw)) if gw[t] > .03]
        if not rel: C["持ったまま 300"] += 1; continue
        t1 = rel[0]; tg = r.get("tgt0"); C["上げて離したのに done でない"] += 1
        if tg is None: rows.append((sk, j["task"][:50], f"ep{j['ep']}", f"上がり最大 {100 * lift.max():.0f}cm 離した t={t1}", "置き場の座標なし", f"終わりの高さ−始め {100 * lift[-1]:+.1f}cm")); continue
        tg = np.array(tg); f = lambda p: 100 * float(np.hypot(*(p[:2] - tg[:2])))
        rows.append((sk, j["task"][:50], f"ep{j['ep']}", f"上がり最大 {100 * lift.max():.0f}cm 離した t={t1}", f"置き場まで水平 始め {f(op[0]):.1f} → 離した直後 {f(op[min(t1 + 5, len(op) - 1)]):.1f} → 終わり {f(op[-1]):.1f}cm", f"終わりの高さ−始め {100 * lift[-1]:+.1f}cm・置き場の高さ−始め {100 * (tg[2] - op[0][2]):+.1f}cm"))
print(ver, "done でない", n, "本:", dict(C))
if V:
    for r in rows: print("  ", *r)

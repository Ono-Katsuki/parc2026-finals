#!/usr/bin/env python3
"""回す版の記録(dbg.jsonl)と結果(json)から、回ごとに: 結果・網が点いた step・回す状態が消えた step(聞き直し)・聞き直しの数・閉じの数・持ったと読んだ step 数を並べる。
   usage: ry_loss.py <fxh/rq_<版>_<組>_<k>>"""
import json, sys
b = sys.argv[1]; R = json.load(open(b + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", []))
E = []; cur = None
for l in open(b + ".dbg.jsonl"):
    r = json.loads(l)
    if "t" not in r or r.get("t") in (0, 1) and (cur is None or len(cur) > 1): cur = []; E.append(cur)
    cur.append(r)
E = [e for e in E if len(e) > 1]; print(len(E), len(R))
for i, (e, r) in enumerate(zip(E, R)):
    on = [bool(x.get("ry") and x["ry"][0] is True) for x in e]; t_on = next((x["t"] for x, o in zip(e, on) if o), None)
    t_off = next((e[j]["t"] for j in range(1, len(e)) if on[j - 1] and not on[j]), None)
    g = [x.get("g", -1) for x in e]; ncl = sum(1 for j in range(1, len(g)) if g[j] > 0 and g[j - 1] <= 0); nh = sum(1 for x in e if x.get("held"))
    res = "衝" if r.get("collided") else ("ok" if r.get("done") else "--")
    print(f"{i:2d} {r['task'][:14]:14s} {r['task'][-34:]:34s} {res} s{r['steps']:3d} 点 {t_on} 消 {t_off} 聞き直し {max(x.get('nrq', 0) for x in e)} 閉じ {ncl:2d} 持ち {nh:3d} 最接近 {100 * r.get('ee_to_obj_min', 0):.1f}cm 上がり {100 * r.get('obj_lift_max', 0):.1f}cm 残り {100 * r.get('obj_to_target', 0):.1f}cm")

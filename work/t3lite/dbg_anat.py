#!/usr/bin/env python3
"""★ 11/22 失敗の解剖(測定専用の書き出し dbg.jsonl + 結果の json を本ごとに突き合わせる)。
   本ごと: 掴む見当のずれ(prior[:3] − obj0)・置く見当のずれ(prior[3:6] − tgt0)・最初に持った step・聞き直しの回数・最後の step・成否。
   失敗の型: 見えない(見当 > 12cm)/ 掴めない(持てず)/ 運べない(持ったが done でない)/ 衝突。途中のファイルは読まない(json は e2eqx の終わりに出る)。
   usage: dbg_anat.py <fxh/rq_<版>_<組>_<k>> [...]   (拡張子なしの共通部分)"""
import json, sys, collections, numpy as np
tot = collections.Counter()
for base in sys.argv[1:]:
    R = json.load(open(base + ".json")); E = []
    for l in open(base + ".dbg.jsonl"):
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    if len(E) != len(R): print(f"★ 本数が合わない {base} dbg {len(E)} json {len(R)}"); continue
    for r, e in zip(R, E):
        ok = r["done"] and not r["collided"]; p = np.array(e[0]["prior"][:6], float); o = np.array(r["obj0"] if r.get("obj0") is not None else [np.nan] * 3, float); g = np.array(r["tgt0"] if r.get("tgt0") is not None else [np.nan] * 3, float)
        dg = float(np.linalg.norm((p[:3] - o)[:2])) * 100; dp = float(np.linalg.norm((p[3:6] - g)[:2])) * 100
        h = [x["t"] for x in e if x["held"]][:1]; nq = max(x["nrq"] for x in e)
        kind = "成功" if ok else "衝突" if r["collided"] else "見えない" if dg > 12 else "掴めない" if not h else "運べない"
        tot[kind] += 1
        if "-v" in sys.argv[0] or not ok or True:
            print(f"{kind:4s} {r['task'][:44]:44s} ep{r['ep']} step {r['steps']:3d} 掴む見当 {dg:5.1f}cm 置く見当 {dp:5.1f}cm 持った {h[0] if h else '-':>4} 聞き直し {nq} 物−的 {r['obj_to_target']*100:5.1f}cm 持ち上げ {r['obj_lift_max']*100:4.1f}cm")
print("計:", dict(tot))

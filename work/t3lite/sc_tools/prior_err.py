import json, sys, numpy as np
for f in sys.argv[1:]:
    R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", []))
    L = [json.loads(l) for l in open(f + ".dbg.jsonl")]; E = []
    for l in L:
        if not E or l["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(l)
    print(f.split("/")[-1], "dbg の回", len(E), "/ 結果", len(R), "| 成功", sum(bool(r["done"]) and not r["collided"] for r in R), "衝突", sum(bool(r["collided"]) for r in R))
    for i, r in enumerate(R):
        if i >= len(E): break
        l = E[i][0]; pr = np.array(l["prior"], float); o0 = np.array(r.get("obj0", [np.nan] * 3), float); lf = max(x.get("lf", 0) for x in E[i]); cl = [x["t"] for x in E[i] if x.get("g", -1) > 0][:1]
        rmin = min(float(np.linalg.norm(x["r0"])) for x in E[i])
        print(f"  {r['task'][:2]}{r['task'].split('KITCHEN_')[-1][:8]} ep{r['ep']} {'✔' if r['done'] and not r['collided'] else '衝' if r['collided'] else '✗'} {r['steps']:3d} | 見当−本当 xy {np.round((pr[:2] - o0[:2]) * 100, 1)} z {100 * (pr[2] - o0[2]):+.1f} | 最接近 {100 * r.get('ee_to_obj_min', float('nan')):.1f} 持上 {100 * r.get('obj_lift_max', float('nan')):.1f} | 初めて閉じる t {cl} 補正器の残り最小 {100 * rmin:.1f} | 問い直し {max(x.get('nrq', 0) for x in E[i])}")

"""開き切った指 + 直前の自分の指令が「開く」なのに、浮きの読み(lf > 0)だけで「持っている」になった step を、回ごとに数える(記録の読みだけ)。
   usage: lf_scan.py <fxh/rq_<版>_<組>_<k>> ..."""
import sys, json, numpy as np
WT = float(__import__("os").environ.get("WT", ".039"))
tot = {}
for f in sys.argv[1:]:
    R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", [])); E = []
    for l in open(f + ".dbg.jsonl"):
        if not l.startswith("{"): continue
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    print(f.split("/")[-1], len(R), len(E))
    for i, (r, e) in enumerate(zip(R, E)):
        ok = bool(r["done"]) and not r["collided"]; s = "ok" if ok else ("衝" if r["collided"] else "--")
        ev = [y["t"] for u, y in zip(e, e[1:]) if y["held"] and not y["hf"] and y["lf"] > 0 and y["w"] > WT and u["g"] < 0]
        ev2 = [y["t"] for u, y in zip(e, e[1:]) if y["held"] and not y["hf"] and y["lf"] > 0 and u["g"] < 0]   # 幅を問わない
        cl = [y["t"] for u, y in zip(e, e[1:]) if u["g"] < 0 < y["g"]]
        k = (s, bool(ev)); tot[k] = tot.get(k, 0) + 1
        if ev or ev2: print(f"  {i:2d} {str(r.get('task', '?'))[:44]:44s} {s} s{int(r.get('steps', 0)):3d} | 開き切り+開く指令のあとの浮き {len(ev):3d} step(最初 {ev[0] if ev else -1:3d})・幅を問わず {len(ev2):3d}(最初 {ev2[0] if ev2 else -1}) | 閉じ {len(cl)} 回 最初 {cl[0] if cl else -1}")
print("集計 (結果, 事象あり): 本数", sorted(tot.items()))

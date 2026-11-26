#!/usr/bin/env python3
"""本の課題だけ: 起動時の答えの鍵と向きの読み・掴む直前の手の向き(st[3:6])・物の初期姿勢(obj0 全部)・結果を 1 行ずつ。
usage: bookyaw.py <課題名の一部> <名_条件> [<名_条件> ...]"""
import json, sys
key = sys.argv[1]
for n in sys.argv[2:]:
    for k in (0, 1):
        try:
            R = json.load(open(f"/root/sim/out/{n}_{k}.json")); A = [l.rstrip("\n") for l in open(f"/root/sim/out/{n}_{k}.xlog.ans")][1:]
        except Exception as e: print("★", n, k, e); continue
        R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
        eps, cur = [], None
        for l in open(f"/root/sim/out/{n}_{k}.xlog"):
            d = json.loads(l)
            if "reset" in d: cur = []; eps.append(cur)
            elif "x" in d and cur is not None: cur.append(d)
        eps = [e for e in eps if e]
        if len(A) != len(R) or len(eps) != len(R): print("★ 数が合わない", n, k, len(R), len(A), len(eps)); continue
        for r, a, e in zip(R, A, eps):
            if key not in r["task"]: continue
            d = json.loads(a)
            small = {q: v for q, v in d.items() if q not in ("ans0", "ans", "ansf", "cm", "jev", "req")}
            # 最初に閉じる指令を出した step の手の向きと高さの差
            c = next((x for x in e if x["g"] > 0), e[-1])
            print(f"{n} {r['task'][2:16]} ep{r['ep']} done {int(bool(r['done']))} step {r['steps']:3d} 持上 {r.get('obj_lift_max', -1):.3f} 物 {[round(v, 3) for v in (r.get('obj0') or [])]}")
            print(f"     閉じ始め t{c['t']} 手の向き {' '.join('%+.2f' % v for v in c['x'][3:6])} 読みとの差 {' '.join('%+.3f' % v for v in c['x'][8:11])} | pick {json.loads(d['ans'])['pick']} | {json.dumps(small)[:330]}")

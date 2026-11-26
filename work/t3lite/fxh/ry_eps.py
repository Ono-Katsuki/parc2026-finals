#!/usr/bin/env python3
"""★ 11/22 回してつまむ網の版の通しを 1 本ずつ読む(測定専用): t=0 の網の判断(dbg の ry = [回す, 側, 寄せ m, 直角 m, yaw 度, 手の側])と結果を並べ、比べる版(向きを外から与えた版など)の同じ本の結果を横に置く。
   usage: ry_eps.py <fxh/rq_<版>_<組>_<k>(拡張子なし)> [比べる版の同じ形のパス ...]
   注意: dcl は回ごとに什器の位置が変わる(決定的でない)ので、本ごとの比べは d951 だけ。"""
import json, sys, numpy as np
def load(f):
    R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", [])); E = []
    try:
        for l in open(f + ".dbg.jsonl"):
            if not l.startswith("{"): continue
            r = json.loads(l)
            if not E or r["t"] < E[-1][-1]["t"]: E.append([])
            E[-1].append(r)
    except FileNotFoundError: pass
    return R, E
R, E = load(sys.argv[1]); O = [load(f)[0] for f in sys.argv[2:]]
ok = lambda r: bool(r["done"]) and not r["collided"]
print(sys.argv[1].split("/")[-1], "結果", len(R), "dbg", len(E), "| 成功", sum(ok(r) for r in R), "done", sum(bool(r["done"]) for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 網が回した回", sum(bool(e[0].get("ry", [0])[0]) for e in E), "| 比べる版の成功", [sum(ok(r) for r in o) for o in O])
for i, r in enumerate(R):
    e = E[i] if i < len(E) else None; s = "ok" if ok(r) else ("衝" if r["collided"] else "--"); o0 = np.array(r.get("obj0", [np.nan] * 3), float)
    t = f"{str(r.get('task', '?'))[:2]}{str(r.get('task', '?'))[10:18]:8s}#{r.get('ep', i)} {s} s{int(r.get('steps', 0)):3d}"
    if e:
        a = e[0]; ry = a.get("ry", [False, 0, 0, 0, 0, 0]); pr = np.array(a["prior"][:3], float); cl = [y["t"] for u, y in zip(e, e[1:]) if u["g"] < 0 < y["g"]]
        t += f" | 回す {'Y' if ry[0] else '-'} 側 {ry[1]:+.0f} d {ry[2] * 100:4.1f} 直角 {ry[3] * 100:+4.1f} yaw {ry[4]:5.1f} | 物 x {o0[0] * 100:+5.1f} y {o0[1] * 100:+6.1f} z {o0[2]:.3f} 見当のずれ xy {np.linalg.norm(pr[:2] - o0[:2]) * 100:5.1f}cm dz {(pr[2] - o0[2]) * 100:+5.1f} | 閉じ {len(cl):2d} 回 最初 {cl[0] if cl else -1:3d} 手の最低 {min(y['e'][2] for y in e):.3f} 最後の hy {e[-1].get('hy')}"
    t += " | 比 " + " ".join(("ok" if ok(o[i]) else ("衝" if o[i]["collided"] else "--")) if i < len(o) else "? " for o in O)
    print(t)

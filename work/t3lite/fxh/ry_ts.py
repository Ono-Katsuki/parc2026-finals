#!/usr/bin/env python3
"""★ 11/22 通しの 1 本の時系列を読む(測定専用): 手 − 物(開始時の物の位置。持ち上げた後は意味が無い)・手の高さ・指の指令・指の幅・手首の向き・頭に渡した物の相対位置 r0。
   usage: ry_ts.py <fxh/rq_<版>_<組>_<k>(拡張子なし)> <本の番号(0 始まり)> [刻み=8]"""
import json, sys, numpy as np
f, k = sys.argv[1], int(sys.argv[2]); dt = int(sys.argv[3]) if len(sys.argv) > 3 else 8
R = json.load(open(f + ".json")); R = R if isinstance(R, list) else R.get("episodes", R.get("results", [])); E = []
for l in open(f + ".dbg.jsonl"):
    if not l.startswith("{"): continue
    r = json.loads(l)
    if not E or r["t"] < E[-1][-1]["t"]: E.append([])
    E[-1].append(r)
r, e = R[k], E[k]; o0 = np.array(r["obj0"], float); a = e[0]; pr = np.array(a["prior"][:3], float)
print(r["task"][:70], "#", r.get("ep"), "done", r["done"], "衝突", r["collided"], "step", r["steps"], "| 物", np.round(o0, 3), "見当 − 物 cm", np.round((pr - o0) * 100, 1), "| ry", a.get("ry"), "| 持ち上がり", round(float(r.get("obj_lift_max", 0)) * 100, 1), "cm")
cl = [y["t"] for u, y in zip(e, e[1:]) if u["g"] < 0 < y["g"]]; op = [y["t"] for u, y in zip(e, e[1:]) if u["g"] > 0 > y["g"]]; print("閉じた t", cl[:12], "開いた t", op[:12])
for y in e:
    if y["t"] % dt and y["t"] not in cl and y["t"] not in op: continue
    h = np.array(y["e"], float); r0 = np.array(y["r0"], float) if y.get("r0") is not None else np.full(3, np.nan)
    print(f"  t {y['t']:3d} 手−物 x {100 * (h[0] - o0[0]):+6.1f} y {100 * (h[1] - o0[1]):+6.1f} z {100 * (h[2] - o0[2]):+6.1f} | g {y['g']:+.0f} w {y.get('w', 0):.3f} held {int(bool(y.get('held')))} hy {y.get('hy') if y.get('hy') is None else round(y['hy'], 1)} | r0+手−物 cm {np.round((r0 + h - o0) * 100, 1)} | nrq {y.get('nrq')} df {y.get('dfire')}")

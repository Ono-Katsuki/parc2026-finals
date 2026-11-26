#!/usr/bin/env python3
"""閉じる間に、指が物をどちらへどれだけ押したかを 1 本ずつ出す(11/23・再生の記録と軌跡から。sim は回さない)。
   閉じ始め = 指が開き切った(gw ≥ .0395)あと、初めて gw < .039 になる step。上がり始め = 物が 5mm 上がった step。
   出す数: 閉じ始めの 手 − 物の原点 [x, y]mm・閉じる間の物の動き [x, y]mm・手首の yaw[度]・支え(採点は外すが動く物)の動き[mm]。
   usage: pick_push.py <版> <組_k …> [-t <課題の一部>]"""
import json, sys, re, glob
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; T = None
if "-t" in sys.argv: T = sys.argv[sys.argv.index("-t") + 1]; a = [x for x in a if x != T]
ver = a[0]
for sk in a[1:]:
    st = sk.rsplit("_", 1)[0]
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l)
        if "task" not in r or (T and T not in r["task"]): continue
        gw = np.array(r["gw"]); op = np.array(r["op"]); n = min(len(gw), len(op))
        o = np.where(gw[:n] > .0395)[0]
        if len(o) == 0: continue
        c = np.where(gw[int(o[0]):n] < .039)[0]
        if len(c) == 0: continue
        tc = int(o[0]) + int(c[0]); up = np.where(op[:n, 2] - op[0, 2] > .005)[0]; up = up[up > tc]; tu = int(up[0]) if len(up) else n - 1
        f = glob.glob(P + f"rq_{ver}_{st}_tj/{r['task']}_ep{r['ep']}.npz")
        if not f: continue
        tj = np.load(f[0], allow_pickle=True)["traj"]; e = tj[min(tc, len(tj) - 1), :3]; q = tj[min(tc, len(tj) - 1), 3:7]
        yaw = np.degrees(np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))   # xyzw
        d = (op[tu] - op[tc]) * 1000; h = (e - op[tc]) * 1000
        S = {**r.get("ser", {}), **r.get("oser", {})}; sup = {k: max(v[:tu + 3]) * 1000 for k, v in S.items() if k != r["obj"] and len(v) > tu and max(v[:tu + 3]) > 3e-4}
        print(f"{sk} {r['task'][:44]:44s} ep{r['ep']} {'done' if r['done'] else '----'}{'衝' if r['collided'] else '  '} 閉 t={tc:3d} 上 t={tu:3d} | 手−物 [{h[0]:+5.0f},{h[1]:+5.0f}] 高さ {h[2]:+4.0f} yaw {yaw:+5.0f} | 物の動き [{d[0]:+5.1f},{d[1]:+5.1f}] | " + " ".join(f"{k} {v:.2f}" for k, v in sup.items()))

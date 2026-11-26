#!/usr/bin/env python3
"""掴む所の見当が 10cm 超外れた回で、見当がどこを指していたかを見る(11/23): 置き場(本当)の近くか = 掴む所と置き場の取り違えか、別の物か。
   usage: swap_chk.py <版> <組_k …>"""
import json, sys, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = sys.argv[1:]; ver = a[0]; n = 0; sw = 0; rows = []
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    D = json.load(open(P + f"dest_{sk}.json")) if os.path.exists(P + f"dest_{sk}.json") else {}
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur)
    for j, E in zip(J, eps):
        o = j.get("obj0")
        if o is None: continue
        o = np.array(o); d = E[0]; e = np.array(d["e"]); pk = e + np.array(d["r0"]); pl = e + np.array(d["r1"]); tg = j.get("tgt0")
        if tg is None and j["task"] in D:
            g = D[j["task"]]; tg = g["pos"][j["ep"] % len(g["pos"])].get(g["goal"][0][1])
        ep = float(np.linalg.norm((pk - o)[:2]))
        if ep < .10: continue
        n += 1; s = "置き場の座標なし"
        if tg is not None:
            tg = np.array(tg); a1 = float(np.linalg.norm((pk - tg)[:2])); a2 = float(np.linalg.norm((pl - o)[:2])); a3 = float(np.linalg.norm((pl - tg)[:2])); od = float(np.linalg.norm((o - tg)[:2]))
            s = f"掴む見当 − 本当の置き場 {100 * a1:5.1f} | 置き場の見当 − 本当の物 {100 * a2:5.1f} | 置き場の見当 − 本当の置き場 {100 * a3:5.1f} | 物 − 置き場(本当) {100 * od:5.1f}"; sw += a1 < .08
        rows.append(f"   {sk} {j['task'][:46]:46s} ep{j['ep']} {'done' if j['done'] else '----'} 上がり {100 * (j.get('obj_lift_max') or 0):4.1f} | 掴む見当の誤差 {100 * ep:5.1f} | {s} | 聞き直し {E[-1]['nrq']}")
print(ver, "始めの掴む見当が 10cm 超外れ", n, "本・うち本当の置き場から 8cm 以内(取り違えの形)", sw, "本")
for r in rows: print(r)

#!/usr/bin/env python3
"""done の回の降下の区間を dbg から並べる(11/23): t, e_z, r1(置き場 − 手), lf, hf, held, w, g(指の出力), dl(終わりの網)。
   usage: desc_trace.py <版> <組_k> <課題の一部> <ep> [始まり t] [刻み]"""
import json, sys
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; ver, sk, key, ep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
t0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0; dt = int(sys.argv[6]) if len(sys.argv) > 6 else 1
J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
    r = json.loads(l)
    if r["t"] < pt and cur: eps.append(cur); cur = []
    cur.append(r); pt = r["t"]
if cur: eps.append(cur)
assert len(eps) == len(J), (len(eps), len(J))
for j, E in zip(J, eps):
    if key in j["task"] and j["ep"] == ep:
        print(j["task"][:70], "ep", ep, "done", j["done"], "steps", j["steps"], "衝突", j["collided"], j.get("col_objs"), "| 見当 物", E[0]["prior"][:3], "置き場", E[0]["prior"][3:6], "| 本当 物", j.get("obj0") and [round(v, 3) for v in j["obj0"]], "的", j.get("tgt0") and [round(v, 3) for v in j["tgt0"]])
        for r in E:
            if r["t"] >= t0 and (r["t"] - t0) % dt == 0: print(f"  t={r['t']:3d} nrq {r['nrq']} e {r['e']} r0 {r['r0']} r1 {r['r1']} lf {r['lf']:+6.1f} hf {int(r['hf'])} held {int(r['held'])} w {r['w']:.4f} g {r['g']:+.2f} dl {r['dl'] if r['dl'] is None else round(r['dl'], 1)}")

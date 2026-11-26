#!/usr/bin/env python3
"""背の高い物の着地: 当たる瞬間の手の高さを、サーバが知っている数(Qwen の掴む点 pk・種類の網の「掴む高さのずれ」kd[0]・ZL・置き場の見当 tz)で言い当てられるかを見る(11/23・sim は回さない)。
   読む物: rq_<版>_<組_k>.json / .dbg.jsonl、rp_<版>_<組_k>.jsonl(物の軌跡 op)、dest_<組_k>.json(置き場が物の回の本当の位置)、t=0 の写し(kd・pk。版は kzs15fdcgyscdbg の同じ組・同じ並び)。
   出す数[cm]: kd0 = 掴む高さのずれ / pk−物 = Qwen の点 − 物の本当の位置(z)/ 手−物 = 持っている間の 手 − 物の原点(z・中央)/ 物−置 = 終わりの 物の原点 − 置き場の本当の位置(z)
              / 手−tz = 終わり(離し始め)の 手 − 置き場の見当(z)/ ZL−tz
   usage: tall_tab.py <版> <組_k …> [-a(置き場が領域の回も)]"""
import json, sys, os
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; A = "-a" in sys.argv; ver = a[0]
for sk in a[1:]:
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    eps.append(cur); R = {}
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l); R[(r["task"], r["ep"])] = r
    D = json.load(open(P + f"dest_{sk}.json")) if os.path.exists(P + f"dest_{sk}.json") else {}
    sd = P + f"rq_kzs15fdcgyscdbg_{sk}.dbg.jsonl.snap/"; S = sorted(os.listdir(sd)) if os.path.isdir(sd) else []
    S0 = [f for f in S if int(np.load(sd + f, allow_pickle=True)["nrq"]) == 0]
    for i, (j, E) in enumerate(zip(J, eps)):
        r = R.get((j["task"], j["ep"]))
        if r is None: continue
        op = np.array(r["op"]); gw = np.array(r["gw"]); up = np.where(op[:, 2] - op[0, 2] > .03)[0]
        if len(up) == 0: continue
        dj = D.get(j["task"]); kind = "物"
        if dj and dj["goal"]: dz = dj["pos"][j["ep"]][dj["goal"][0][1]][2]
        elif r.get("tgt0") is not None: dz = r["tgt0"][2]; kind = "領域"
        else: continue
        if kind == "領域" and not A: continue
        Eu = [d for d in E if d["t"] >= up[0] and d["held"]]
        if not Eu: continue
        rl = [k for k, d in enumerate(Eu) if d["g"] < 0]; dr = Eu[max(rl[0] - 1, 0)] if rl else Eu[-1]
        hm = float(np.median([d["e"][2] - op[min(d["t"], len(op) - 1), 2] for d in Eu[:20]]))
        pre = [d for d in E if d["t"] < up[0] and not d["held"] and d["w"] > .03]; zl = pre[-1]["e"][2] + pre[-1]["r0"][2] if pre else float("nan")
        tz = float(np.median([d["e"][2] + d["r1"][2] for d in Eu])); kd0 = pkz = float("nan")
        if i < len(S0):
            z = np.load(sd + S0[i], allow_pickle=True); kd = z["kd"]; pk = z["pk"]
            try: kd0 = float(kd[0]); pkz = float(pk[2])
            except Exception: pass
        print(f"{sk} {j['task'][:44]:44s} ep{j['ep']} {'done' if j['done'] else '----'} {kind} {'離さず' if not rl else '離した'} | kd0 {kd0 * 100:+5.1f} pk−物 {(pkz - j['obj0'][2]) * 100:+5.1f} ZL−物 {(zl - j['obj0'][2]) * 100:+5.1f} 手−物 {hm * 100:+5.1f} | 物−置(終わり) {(op[-1, 2] - dz) * 100:+5.1f} tz−置 {(tz - dz) * 100:+5.1f} | 手−tz(離す前) {(dr['e'][2] - tz) * 100:+5.1f} ZL−tz {(zl - tz) * 100:+5.1f}")

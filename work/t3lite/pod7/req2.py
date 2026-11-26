"""2 つ運ぶ課題の 1 本ごと: 聞き直しの step・指の切替と手先・1 回目と聞き直しの答え。usage: req2.py <名_条件_シャード> [課題名の一部]"""
import json, sys, glob, numpy as np, os
n = sys.argv[1]; key = sys.argv[2] if len(sys.argv) > 2 else "two_mugs"; O = os.environ.get("OUT", "/root/sim/out")
R = json.load(open(f"{O}/{n}.json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
eps, cur = [], None
for l in open(f"{O}/{n}.xlog"):
    d = json.loads(l)
    if "reset" in d: cur = []; eps.append(cur)
    elif "x" in d and cur is not None: cur.append(d)
eps = [e for e in eps if e]
A = [json.loads(l) for l in open(f"{O}/{n}.xlog.ans")][1:]
print("本", len(R), "記録", len(eps), "答え", len(A))
ai = 0
for r, e in zip(R, eps):
    # この本の答え: req False が 1 つ + 続く req True
    mine = [A[ai]]; ai += 1
    while ai < len(A) and A[ai].get("req"): mine.append(A[ai]); ai += 1
    if key not in r["task"]: continue
    g = glob.glob(f"{O}/{n}_tj/*{r['task'][:60]}*_ep{r['ep']}.npz"); T = np.load(g[0])["traj"]; pos, gr = T[:, :3], T[:, 20]
    sw = [i for i in range(1, len(T)) if gr[i] != gr[i - 1]]
    rq = [d["t"] for i, d in enumerate(e) if i and d["nrq"] != e[i - 1]["nrq"]]
    fire = [d["t"] for i, d in enumerate(e) if i and d["dl"] > 0 and e[i - 1]["dl"] <= 0]
    print(f"ep{r['ep']} done {int(r['done'])} step {r['steps']} 聞き直し {rq} 終わり立ち上がり {fire[:6]} 指の切替 " + " ".join(f"{i}:{gr[i]:+.0f}@({pos[i,0]:.2f},{pos[i,1]:.2f},{pos[i,2]:.2f})" for i in sw[:8]) + f" 最後 ({pos[-1,0]:.2f},{pos[-1,1]:.2f},{pos[-1,2]:.2f})")
    for a in mine: print("     ", "聞き直し" if a.get("req") else "1 回目 ", a["ans"].strip()[:110])

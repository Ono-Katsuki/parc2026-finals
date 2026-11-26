import sys, json, numpy as np
p, ep, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 1
E = []; cur = None
for l in open(p):
    r = json.loads(l)
    if r.get("t") in (0, 1) and (cur is None or r["t"] < cur[-1]["t"]): cur = []; E.append(cur)
    cur.append(r)
R = E[ep]; print("回の数", len(E), "この回の行", len(R), "鍵", sorted(R[0].keys()))
f = lambda v: np.round(np.asarray(v, float), 3).tolist() if isinstance(v, (list, tuple)) else v
for r in R:
    if t0 <= r["t"] <= t1 and (r["t"] - t0) % st == 0: print({k: f(v) for k, v in r.items() if k not in ("ins",)})

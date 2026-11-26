"""学んだ「終わり」が立った本の一覧と、相手の版との step の差。usage: fire1.py <kzd の名_条件> <相手の名_条件>"""
import json, sys, os
a, b = sys.argv[1], sys.argv[2]; O = os.environ.get("OUT", "/root/sim/out")
def rows(n):
    R = []
    for k in (0, 1):
        x = json.load(open(f"{O}/{n}_{k}.json")); x = x if isinstance(x, list) else x.get("rows", x.get("episodes", x))
        eps, cur = [], None
        p = f"{O}/{n}_{k}.xlog"
        if os.path.exists(p):
            for l in open(p):
                d = json.loads(l)
                if "reset" in d: cur = []; eps.append(cur)
                elif "x" in d and cur is not None: cur.append(d)
            eps = [e for e in eps if e]
        if len(eps) != len(x): eps = [None] * len(x)
        R += list(zip(x, eps))
    return R
A, B = rows(a), rows(b); Bd = {(r["task"], r["ep"]): r for r, _ in B}
nf = 0
for r, e in A:
    q = Bd.get((r["task"], r["ep"])); fire = []
    if e: fire = [d["t"] for i, d in enumerate(e) if i and d.get("dl", -1) > 0 and e[i - 1].get("dl", -1) <= 0]
    nf += bool(fire)
    sa, sb = bool(r["done"] and not r["collided"]), bool(q["done"] and not q["collided"])
    if fire or r["steps"] != q["steps"] or sa != sb or r["collided"] != q["collided"]:
        print(f"{r['task'][:58]:58s} ep{r['ep']} 相手 done {int(q['done'])} 衝突 {int(q['collided'])} step {q['steps']:3d} → done {int(r['done'])} 衝突 {int(r['collided'])} step {r['steps']:3d}  終わりの立ち上がり {fire[:5]}")
print("終わりが立った本", nf, "/", len(A))

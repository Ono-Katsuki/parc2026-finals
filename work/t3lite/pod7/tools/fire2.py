"""聞き直しが出た本の一覧(xlog の {"req":1} を本ごとに数える。聞き直し直後の reset 行は本の区切りに数えない)。usage: fire2.py <kzd の名_条件> <相手の名_条件>"""
import json, sys, os
a, b = sys.argv[1], sys.argv[2]; O = os.environ.get("OUT", "/root/sim/out")
def rows(n, xl):
    R = []
    for k in (0, 1):
        x = json.load(open(f"{O}/{n}_{k}.json")); x = x if isinstance(x, list) else x.get("rows", x.get("episodes", x))
        eps = [None] * len(x)
        if xl:
            E, cur, prev = [], None, None
            for l in open(f"{O}/{n}_{k}.xlog"):
                d = json.loads(l)
                if "req" in d and "x" not in d:
                    if cur is not None: cur["rq"].append(cur["t"])
                elif "reset" in d:
                    if not (prev is not None and "req" in prev and "x" not in prev): cur = {"n": 0, "t": 0, "rq": []}; E.append(cur)
                elif "x" in d and cur is not None: cur["n"] += 1; cur["t"] = d["t"]
                prev = d
            E = [e for e in E if e["n"]]
            print(n, k, "本", len(x), "記録", len(E))
            if len(E) == len(x): eps = E
        R += list(zip(x, eps))
    return R
A, B = rows(a, True), rows(b, False); Bd = {(r["task"], r["ep"]): r for r, _ in B}
nf = 0
for r, e in A:
    q = Bd[(r["task"], r["ep"])]; rq = e["rq"] if e else None; nf += bool(rq)
    sa, sb = bool(r["done"] and not r["collided"]), bool(q["done"] and not q["collided"])
    if rq or sa != sb or r["collided"] != q["collided"]:
        print(f"{r['task'][:58]:58s} ep{r['ep']} 相手 done {int(q['done'])} 衝突 {int(q['collided'])} step {q['steps']:3d} → done {int(r['done'])} 衝突 {int(r['collided'])} step {r['steps']:3d}  聞き直し {rq}")
print("聞き直しが出た本", nf, "/", len(A))

"""dbg の記録の ry の欄(先頭 = 回す網が点いたか)を回ごとに数える。usage: ry_on.py <dbg.jsonl> ..."""
import sys, json
for f in sys.argv[1:]:
    E = []
    for l in open(f):
        if not l.startswith("{"): continue
        r = json.loads(l)
        if not E or r["t"] < E[-1][-1]["t"]: E.append([])
        E[-1].append(r)
    on = [i for i, e in enumerate(E) if any(isinstance(r.get("ry"), list) and r["ry"] and r["ry"][0] is True for r in e)]
    print(f.split("/")[-1][:50], "回", len(E), "点いた回", on)

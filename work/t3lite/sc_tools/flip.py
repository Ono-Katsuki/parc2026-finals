import json, sys, glob
def ld(h):
    d = {}
    for f in sorted(glob.glob(h + "_?.json")):
        for r in json.load(open(f)) if isinstance(json.load(open(f)), list) else json.load(open(f)).get("rows", []):
            d[(r["task"], r["ep"])] = r
    return d
a, b = ld(sys.argv[1]), ld(sys.argv[2])
for k in sorted(a):
    if k not in b: continue
    sa = a[k]["done"] and not a[k]["collided"]; sb = b[k]["done"] and not b[k]["collided"]
    if sa != sb: print("得" if sb else "失", k[0][:70], "ep", k[1], "| done", int(a[k]["done"]), "衝突", int(a[k]["collided"]), "step", a[k]["steps"], "→ done", int(b[k]["done"]), "衝突", int(b[k]["collided"]), "step", b[k]["steps"], "持ち上げ", round(b[k].get("obj_lift_max", -1), 3))

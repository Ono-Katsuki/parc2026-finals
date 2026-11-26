import json, glob, sys
# usage: rowcmp.py <課題名の一部> <名_条件> [<名_条件> ...]  1 つの課題の本を、走りごとに並べる(done・衝突・step・持ち上げ・寄り・置き先まで)
def rows(n):
    r = {}
    for f in sorted(glob.glob(f"/root/sim/out/{n}_?.json")):
        d = json.load(open(f)); d = d["rows"] if isinstance(d, dict) and "rows" in d else d
        for x in d: r[(x["task"], x["ep"])] = x
    return r
pat = sys.argv[1]; names = sys.argv[2:]; R = {n: rows(n) for n in names}
keys = sorted({k for n in names for k in R[n] if pat in k[0]})
for k in keys:
    print(k[0][:66], "ep", k[1])
    for n in names:
        x = R[n].get(k)
        if x is None: continue
        print("   %-11s done %d 衝突 %d step %3d 持上 %5.1fcm 寄り %4.1fcm 置き先 %6.1fcm" % (n, int(x["done"]), int(x["collided"]), x["steps"], x["obj_lift_max"] * 100, x["ee_to_obj_min"] * 100, x["obj_to_target"] * 100))

import json, glob, sys
def rows(n):
    R = {}
    for f in sorted(glob.glob(f"/root/sim/out/{n}_?.json")):
        r = json.load(open(f)); r = r if isinstance(r, list) else r.get("rows", r.get("episodes", r))
        for x in r: R[(x["task"], x["ep"])] = x
    return R
a, b = rows(sys.argv[1]), rows(sys.argv[2])
ok = lambda x: bool(x["done"] and not x["collided"])
for k in sorted(a):
    if k in b and ok(a[k]) != ok(b[k]):
        for nm, x in ((sys.argv[1], a[k]), (sys.argv[2], b[k])):
            print(f"{'得' if ok(b[k]) else '失'} {k[0][:58]:58s} ep{k[1]} {nm:9s} done {int(x['done'])} 衝突 {int(x['collided'])} step {x['steps']:3d} 寄り {x.get('ee_to_obj_min', -1) * 100:5.1f}cm 持ち上げ {x.get('obj_lift_max', -1) * 100:5.1f}cm 動き {x.get('obj_moved', -1) * 100:5.1f}cm 置き先まで {x.get('obj_to_target', -1) * 100:5.1f}cm(最初 {x.get('obj_to_target0', -1) * 100:5.1f})")

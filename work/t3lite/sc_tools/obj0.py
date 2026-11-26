import json, sys, glob, numpy as np
for h in sys.argv[1:]:
    fs = sorted(glob.glob(h + "*.json")); print("==", h.split("/")[-1], len(fs))
    for f in fs:
        R = json.load(open(f)); R = R if isinstance(R, list) else R.get("results", R.get("episodes", []))
        for r in R:
            o = r.get("obj0") or [0, 0, 0]
            print("  %-30s ep%d %s 衝突%d step %3d | 椀の始め [%+.3f %+.3f %.3f] 動き %.2f 上げ %.2f 手との最小 %.3f %s" % (r["task"][:30], r["ep"], "✔" if r["done"] and not r["collided"] else "✗", int(r["collided"]), r["steps"], o[0], o[1], o[2], r.get("obj_moved", -1), r.get("obj_lift_max", -1), r.get("ee_to_obj_min", -1), str(r.get("cond", ""))[:40]))

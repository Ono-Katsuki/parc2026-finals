import sys, json, glob, os, numpy as np
def load(d):
    r = {}
    for f in glob.glob(d + "/*.npz"):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        r[m["task_id"]] = (m["category"], m["episodes"])
    return r
def summ(r):
    s = c = t = n = 0; j = []
    for k, (cat, eps) in r.items():
        for e in eps:
            n += 1; s += e["success"]; c += e["collided"]
            t += (not e["success"] and not e["collided"] and e["steps"] >= 300); j.append(e["jerk"])
    return n, s, c, t, float(np.mean(j)) if j else 0.0
for d in sys.argv[1:]:
    r = load(d); n, s, c, t, j = summ(r)
    print("%-28s n=%d 成功=%d 衝突=%d 時間切れ=%d jerk平均=%.0f" % (os.path.basename(d), n, s, c, t, j))
    bycat = {}
    for k, (cat, eps) in r.items():
        a = bycat.setdefault(cat, [0, 0]); a[0] += sum(e["success"] for e in eps); a[1] += len(eps)
    print("   ", {k: "%d/%d" % (v[0], v[1]) for k, v in sorted(bycat.items())})

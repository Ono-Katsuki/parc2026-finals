# 途中経過: 両方に結果がある課題だけで成功(done かつ非衝突)を数える
import sys, glob, json, numpy as np
def load(d):
    o = {}
    for p in glob.glob(d + "/*.npz"):
        try: m = json.loads(str(np.load(p, allow_pickle=True)["meta"])); e = m["episodes"][0]
        except Exception: continue
        o[m["task_id"]] = (bool(e.get("success")) and not bool(e.get("collided")), int(e.get("steps") or 0))
    return o
a, b = load(sys.argv[1]), load(sys.argv[2]); c = sorted(set(a) & set(b))
both = [t for t in c if a[t][0] and b[t][0]]
print("共通", len(c), "新", sum(a[t][0] for t in c), "候補", sum(b[t][0] for t in c), "得", sum(a[t][0] and not b[t][0] for t in c), "失", sum(b[t][0] and not a[t][0] for t in c),
      "両方成功の step 比", round(float(np.median([a[t][1] / b[t][1] for t in both])), 3) if both else None)

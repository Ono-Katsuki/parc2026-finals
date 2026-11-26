#!/usr/bin/env python3
"""★ 11/20 Qwen が答えた物の名前から決まる掴み方の値(kind_net.label)が、本当の物の名前から決まる値と合うかを通しの記録で数える(測定専用)。usage: nm.py <名> ..."""
import json, sys, re, os, numpy as np
D = "work/t3lite/pod7/out"
def label(n):
    n = n.lower().replace("_", " "); rv = ((0.040, 0.035) if "white" in n else (0.053, 0.052)) if "bowl" in n else (0.053, 0.052) if "plate" in n else ((0.044, 0.139) if "red" in n else (0.049, 0.103) if "yellow" in n else (0.047, 0.110)) if "mug" in n else None
    return [0.85 if "book" in n else -0.2 if "pudding" in n else 0.7 if "salad" in n else 0.0, float("book" in n), float("moka" in n), float("fry" in n), float(rv is not None), rv[0] / 0.05 if rv else 0.0, rv[1] / 0.1 if rv else 0.0]
for A in sys.argv[1:]:
    n = bad = 0; out = []
    for k in (0, 1):
        ra = [r for r in json.load(open(f"{D}/{A}_{k}.json")) if isinstance(r, dict) and "task" in r]
        an = [a for a in map(json.loads, open(f"{D}/{A}_{k}.xlog.ans")) if not a["req"]][-len(ra):]
        for a, r in zip(an, ra):
            f = f"{D}/{A}_{k}_gt/{r['task'][:120]}_ep{r['ep']}.npz"
            if not os.path.exists(f): continue
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); q = re.search(r'"object"\s*:\s*"([^"]*)"', a["ans0"]); q = q.group(1) if q else ""
            n += 1
            if label(q) != label(m["obj_name"] or ""): bad += 1; out.append(f"{r['task'][:50]} ep{r['ep']}: Qwen「{q}」本当「{m['obj_name']}」")
    print(A, f"{n} 本中 名前からの値が違う {bad}"); [print("   ", o) for o in out[:14]]

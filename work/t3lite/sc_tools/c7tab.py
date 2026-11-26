import glob, json, sys, collections, numpy as np
for d in sys.argv[1:]:
    fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); C = collections.Counter(); T = set(); Z = collections.defaultdict(list); nb = 0
    for f in fs:
        try: m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception: continue
        C[str((m.get("init") or ["?"])[0])] += 1; T.add(m.get("task", "?")); n = (m.get("obj_name") or "").lower(); p = (m.get("world") or {}).get("obj")
        if "bowl" in n and p is not None:
            nb += 1
            if 1.03 <= p[2] <= 1.10 or 0.912 <= p[2] <= 0.955: Z[m.get("task", "?")[:58]].append(round(p[2], 3))
    print(d, "枚", len(fs), "課題", len(T), "init の出どころ", dict(C.most_common(5)), "椀", nb)
    for t, z in sorted(Z.items()): print("    椀 z が引き出しの高さの帯:", t, len(z), "z", min(z), "〜", max(z))

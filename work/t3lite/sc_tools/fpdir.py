import re, sys, numpy as np, json
SC = sys.argv[1]; A, B = sys.argv[2], sys.argv[3]
def rd(n, k):
    D = {}; t0 = None
    for l in open(f"{SC}/fry{n}_{k}.log"):
        if l.startswith("  t  0 "): t0 = l
        elif "累計" in l and t0:
            q = re.search(r"物-手 \[([^\]]*)\] 本当 \[([^\]]*)\]", t0)
            a = np.array([float(v) for v in q.group(1).split()]); b = np.array([float(v) for v in q.group(2).split()])
            D[(l.split()[0], l.split()[1])] = (a - b, "成功 True" in l); t0 = None
    return D
for k in "whu":
    T, Mo = rd(A, k), rd(B, k)
    for key in sorted(T):
        if key not in Mo: continue
        (dt, st), (dm, sm) = T[key], Mo[key]
        at = np.degrees(np.arctan2(dt[1], dt[0])); am = np.degrees(np.arctan2(dm[1], dm[0])); de = (am - at + 180) % 360 - 180
        if np.hypot(*dt[:2]) > 30: continue
        print("%s %-46s %s 本当の向き %+5.0f 網 %+5.0f 差 %+5.0f 掴む点の差 %4.1fcm 成否 %d/%d" % (k, key[0][:46], key[1], at, am, de, np.hypot(*(dm - dt)[:2]), st, sm))

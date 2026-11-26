#!/usr/bin/env python3
"""2 つの走りの本ごとの step を並べる(両方成功の本だけ・step が違う本を列挙)。usage: stepcmp.py <名_条件 a> <名_条件 b>"""
import json, glob, sys, statistics as st
def load(n):
    d = {}
    for f in sorted(glob.glob(f"/root/sim/out/{n}_?.json")):
        for r in json.load(open(f)) if isinstance(json.load(open(f)), list) else json.load(open(f)).get("rows", []):
            d[(r["task"], r["ep"])] = r
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
ok = lambda r: bool(r["done"]) and not r["collided"]
both = [k for k in a if k in b and ok(a[k]) and ok(b[k])]
da = [a[k]["steps"] for k in both]; db = [b[k]["steps"] for k in both]
print(f"両方成功 {len(both)} 本  step 平均 {st.mean(da):.1f} → {st.mean(db):.1f}  中央 {st.median(da)} → {st.median(db)}  合計 {sum(da)} → {sum(db)}")
ch = [(k, a[k]["steps"], b[k]["steps"]) for k in both if a[k]["steps"] != b[k]["steps"]]
print(f"step が違う本 {len(ch)}: 短くなった {sum(1 for _, x, y in ch if y < x)} 長くなった {sum(1 for _, x, y in ch if y > x)}")
for k, x, y in sorted(ch, key=lambda t: t[2] - t[1]): print(f"   {k[0][:58]:58s} ep{k[1]} {x} → {y} ({y - x:+d})")
oth = [(k, a[k], b[k]) for k in a if k in b and k not in both and (a[k]["steps"] != b[k]["steps"] or a[k]["collided"] != b[k]["collided"] or a[k]["done"] != b[k]["done"])]
for k, x, y in oth: print(f"   他 {k[0][:54]:54s} ep{k[1]} done {int(bool(x['done']))} 衝突 {int(bool(x['collided']))} step {x['steps']} → done {int(bool(y['done']))} 衝突 {int(bool(y['collided']))} step {y['steps']}")

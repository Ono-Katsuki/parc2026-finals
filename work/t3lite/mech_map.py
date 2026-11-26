#!/usr/bin/env python3
"""★ 11/21 測定専用: 通しの結果を課題名の頭の字(A_/C_/D_/E_/F_ = 生成の機構)ごとに数える。
   usage: mech_map.py <結果 json の頭(…_{0,1}.json の手前まで)> …   例: work/t3lite/fxh/zf03_u951 work/t3lite/pod7/out/kzpt_ucl"""
import json, sys, glob, collections
for h in sys.argv[1:]:
    R = []
    for f in sorted(glob.glob(h + "_?.json")):
        r = json.load(open(f)); R += r if isinstance(r, list) else r.get("rows", r.get("episodes", []))
    C = collections.defaultdict(lambda: [0, 0, set(), set()])
    for r in R:
        t = r.get("task") or r.get("task_id"); k = t[:2]; s = bool(r.get("done")) and not r.get("collided")
        C[k][0] += s; C[k][1] += 1; C[k][2].add(t); (C[k][3].add(t) if s else None)
    print(f"== {h.split('/')[-1]}: 成功 {sum(v[0] for v in C.values())} / {sum(v[1] for v in C.values())}  " + "  ".join(f"{k} {v[0]}/{v[1]}(課題 {len(v[3])}/{len(v[2])})" for k, v in sorted(C.items())))

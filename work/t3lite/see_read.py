#!/usr/bin/env python3
"""★ 11/06 see_eval の結果を加工の重さで分けて読む。usage: see_read.py <eval json> [data]"""
import json, re, sys
import numpy as np
d = sys.argv[2] if len(sys.argv) > 2 else "work/t3lite/see_ds"
te = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/test.jsonl")}; o = json.load(open(sys.argv[1]))
def cls(v):
    m = re.search(r"\|v(\d+)_(\d+)_(\d+)_(\d+)_(\d+)", v or ""); n = re.search(r"\|n(\d+)", v or "")
    cam = bool(m) and m.groups() != ("0", "0", "100", "0", "0")
    return ("視点あり" if cam else "視点なし") + ("・ノイズ" if n and int(n.group(1)) > 0 else "")
pc = lambda v: np.round(np.percentile(v, [25, 50, 75]), 1).tolist()
ok = [x for x in o if x["err"] is not None]
for c in sorted({cls(te[x["id"]]["vis"]) for x in ok}):
    u = [x for x in ok if cls(te[x["id"]]["vis"]) == c]
    print(f"{c:10s} {len(u):3d} at {pc([x['err'] for x in u])} 距離 {pc([x['dist'] for x in u])} 定数 {pc([x['base'] for x in u])} 種類 {np.mean([x['kind'] == x['gt'] for x in u]):.2f}")
far = [x for x in ok if x["dist"] > 8]; print("8cm より遠い例", len(far), "誤差/距離 中央", round(float(np.median([x["err"] / x["dist"] for x in far])), 2), "(1.0 = 動かないのと同じ)")
print("答えの種類数", len({x["text"].strip() for x in ok}), "/", len(ok))

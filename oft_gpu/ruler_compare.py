#!/usr/bin/env python3
"""★ 11/02 init が変わる物差し(t1r・t2・t2colB = 課題 × 4 本、本 i = init i・seed 200+i)の結果を、課題 × 本の対で比べる。
  初期状態 0(π が暗記した条件)と 1〜3(暗記していない条件)に分けて、π の暗記の上積みが init を変えても残るかを見る。
  成功 = success かつ非衝突。符号検定は割れた対だけ(両側)。記録 records/2026-10-30/r3x.md(ユーザーの指示)。
usage: ruler_compare.py <基準の置き場> <置き場>... (名前は置き場の名前)
  例: ruler_compare.py results/r3_r3t2m3c50000_t2 results/eval_r1sub_t2 results/eval_r2t1sel18k_t2 results/r3_pibase_t2
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def load(d):
    out = {}
    for f in glob.glob(str(Path(d) / "*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        io = int(m.get("init_off") or 0)
        for i, e in enumerate(m["episodes"]):
            out[(m["task_id"], io + i)] = (bool(e.get("success")) and not bool(e.get("collided")), bool(e.get("collided")), int(e.get("steps") or 0))
    return out


dirs = sys.argv[1:]
res = {Path(d).name: load(d) for d in dirs}
names = list(res)
base = names[0]
keys = sorted(set.intersection(*(set(r) for r in res.values())))
print(f"共通の対 {len(keys)}(課題 {len({k[0] for k in keys})})")
for n in names:
    r = res[n]
    ok = lambda sel: sum(r[k][0] for k in keys if sel(k))
    print(f"  {n:34s} 全 {ok(lambda k: True):4d} | init 0: {ok(lambda k: k[1] == 0):3d} | init 1〜3: {ok(lambda k: k[1] > 0):4d} | 衝突 {sum(r[k][1] for k in keys):3d}")
for n in names[1:]:
    for lab, sel in (("全", lambda k: True), ("init 0", lambda k: k[1] == 0), ("init 1〜3", lambda k: k[1] > 0)):
        ks = [k for k in keys if sel(k)]
        w = sum(res[base][k][0] and not res[n][k][0] for k in ks); l = sum(res[n][k][0] and not res[base][k][0] for k in ks)
        print(f"  {base} vs {n} [{lab}]: 得 {w}・失 {l}(p={sign_p(w, l):.3g})")

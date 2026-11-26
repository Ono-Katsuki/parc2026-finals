#!/usr/bin/env python3
"""★ 11/21 2 つの評価結果の対で、成功が入れ替わった課題を名前つきで並べる(失 = B だけ成功・得 = A だけ成功)。
   各行: 差し替えた課題か・A の終わり方(衝突 / 時間切れ / done せず)と step・B の step。家族(場面)ごとの数も出す。
   usage: rt_losers.py <置き場 A> <置き場 B> <差し替えた task_id の txt>   印 RT_LOSERS_DONE"""
import collections, json, re, sys
from pathlib import Path

import numpy as np


def L(d):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        try: m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception: continue   # 書きかけの本
        e = m["episodes"][0]; out[m["task_id"]] = (bool(e["success"]) and not bool(e["collided"]), bool(e["success"]), bool(e["collided"]), int(e["steps"]))
    return out


def kind(r): return "成功" if r[0] else "衝突" if r[2] else "時間切れ" if r[3] >= 300 else "done せず"


def fam(t): m = re.match(r"([A-Z_]+SCENE\d+|[a-z_]+?)_", t); return m.group(1) if m else t[:20]


A, B = L(sys.argv[1]), L(sys.argv[2]); rep = set(Path(sys.argv[3]).read_text().split()); ts = sorted(set(A) & set(B))
for nm, cond in (("失(B だけ成功)", lambda t: B[t][0] and not A[t][0]), ("得(A だけ成功)", lambda t: A[t][0] and not B[t][0])):
    sel = [t for t in ts if cond(t)]; print(f"== {nm}: {len(sel)} 本 / {len(ts)}")
    for t in sel: print(f"  {'差替' if t in rep else '元  '}  A {kind(A[t])} {A[t][3]:3d}・B {kind(B[t])} {B[t][3]:3d}  {t[:110]}")
    c = collections.Counter((kind(A[t]) if 'B だけ' in nm else kind(B[t])) for t in sel); print("  終わり方:", dict(c))
print("RT_LOSERS_DONE")

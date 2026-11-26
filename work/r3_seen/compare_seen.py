#!/usr/bin/env python3
"""10/29 r3pa の暗記の判定の集計(eval_seen_mac.sh がジョブごとに呼ぶ)。
同じ課題・同じ init・同じ seed の対で π ベースと r3pa を比べる。成功 = success かつ非衝突(採点と同じ門)。
  S 学習済み = init 0〜3 のうち r3pa の配合に入っていた init(採点の init と同じ番号・seed は別)
  S 未学習  = init 0〜3 のうち集めたが配合に入らなかった init(π が失敗した・衝突した・ふるいで落ちた)
  F         = init 40〜43(どのプールも集めていない)
符号検定は対が割れたものだけで両側。jerk は両方成功した対の比(r3pa / ベース)の中央値と、減った対の割合の符号検定。
"""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path("work/r3_seen")
A, B = (sys.argv[1:3] if len(sys.argv) >= 3 else ("base", "r3pa60k"))
tab = json.load(open(R / "seen_r3pa_table.json"))["rows"]


def load(tag):
    out = {}
    for f in glob.glob(str(R / "eval" / tag / "*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        io, s0 = int(m.get("init_off") or 0), int(m["seed0"])
        for e in m["episodes"]:
            out[(m["task_id"], io + int(e["seed"]) - s0)] = e
    return out


def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def ok(e): return bool(e.get("success")) and not e.get("collided")


rows = []
for st in ("S", "F"):
    a, b = load(f"{A}_{st}"), load(f"{B}_{st}")
    for k in sorted(set(a) & set(b)):
        tid, ini = k
        t = tab.get(tid)
        if t is None: continue
        cond = "F" if st == "F" else ("S 学習済み" if (t["ol"] or ini in t["trained_inits"]) else "S 未学習")
        rows.append((cond, t["cat"], tid, ini, a[k], b[k]))
if not rows:
    print(f"(まだ対が無い: {A} と {B} の両方が要る)"); sys.exit(0)


def summ(rs, label):
    n = len(rs); sa = sum(ok(r[4]) for r in rs); sb = sum(ok(r[5]) for r in rs)
    w = sum(ok(r[5]) and not ok(r[4]) for r in rs); l = sum(ok(r[4]) and not ok(r[5]) for r in rs)
    ca = sum(bool(r[4].get("collided")) for r in rs); cb = sum(bool(r[5].get("collided")) for r in rs)
    js = [(r[5]["jerk"], r[4]["jerk"]) for r in rs if ok(r[4]) and ok(r[5]) and r[4].get("jerk") and r[5].get("jerk")]
    jr = np.median([x / y for x, y in js]) if js else float("nan"); jd = sum(x < y for x, y in js)
    print(f"  {label:<22} 対 {n:>3} | {A} {sa:>3} ({100*sa/max(n,1):4.1f}%) → {B} {sb:>3} ({100*sb/max(n,1):4.1f}%) | 得 {w:>2}・失 {l:>2} p={sign_p(w, l):.3f}"
          f" | 衝突 {ca}→{cb} | jerk ×{jr:.3f}(減 {jd}/{len(js)}, p={sign_p(jd, len(js) - jd):.3g})")


print(f"== {A} vs {B}(同じ課題・init・seed の対)")
for cond in ("S 学習済み", "S 未学習", "F"):
    rs = [r for r in rows if r[0] == cond]
    if rs: summ(rs, cond)
summ(rows, "全部")
print("  カテゴリ別(S+F)")
for c in sorted({r[1] for r in rows}):
    summ([r for r in rows if r[1] == c], "  " + c[:18])

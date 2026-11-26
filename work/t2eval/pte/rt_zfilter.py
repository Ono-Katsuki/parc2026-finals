#!/usr/bin/env python3
"""★ 11/20 rt_guard.py の |z|>3 の線を、束ねた全体でなく 1 本ごとにも当てて、外れた本を採る本の一覧から抜く(抜いた本は元の手本のまま = 締める側だけ)。
   経緯: 段 A の 956 本は束ねた点検で 次元 4(回転)の |z|>3 が 元 1.32% → 新 2.85%(線 2.18%)で不合格。行き過ぎは電子レンジ・引き出しの椀・引き出しを開ける家族に集中(rt_zscan.py)。
   規則(歩留まりを見る前に決めた): 腕 6 次元のそれぞれで、1 本の |z|>3 の step の割合が 元の同じ本の割合 × 1.5 + 0.2 ポイント 以内(rt_guard の束ねた線と同じ形)。
     z は rt_guard と同じ = 一覧の対の元の本を全部合わせた平均・標準偏差。元に行き過ぎが無い本(100 step 前後)は、新にも 1 step も無いことになる。
   規則 2(同じく見る前に決めた・23:10): 回転の 3 次元で、1 本の |a| の最大が、一覧の元の本の束が一度でも使った最大を超えない(元の束が使わなかった大きさの回転の指令を学習に入れない。
     教訓 parc2026-servo-is-bangbang・parc2026-action-dist-must-match-base)。並進は腕の上限 1.0 で頭打ちで、飽和の線(rt_guard)が見ているので当てない。
   規則 3(11/20 23:50。最終の一覧 1,067 本が束ねた点検の「グリッパの回数が同じ ≥ 99%」に 98.8% で落ちた → 線は動かさず 1 本ごとに締める): グリッパの切り替えの回数、最初の向き、最後の向きが元の本と同じ本だけ残す。
   抜いた後の一覧は rt_guard.py でもう一度(束ねた線のまま)点検する。
   usage: RT_SET=t1 rt_zfilter.py <take.json> <出力 take.json>   印 RT_ZFILTER_DONE"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import rt_guard as G

T = json.load(open(sys.argv[1])); rows = []
for on, out in sorted(T.items()):
    o = G.load(G.ORIG / on); n = G.load(out)
    if o["ok"] and n["ok"]: rows.append((on, out, o["a"][:, :6], n["a"][:, :6], o["tog"] == n["tog"] and o["g0"] == n["g0"] and o["g1"] == n["g1"]))
ao = np.concatenate([r[2] for r in rows]); mu = ao.mean(0); sd = ao.std(0) + 1e-9; mxo = np.abs(ao[:, 3:6]).max(0)
keep = {}; why = collections.Counter(); by = collections.Counter()
for on, out, a, b, gsame in rows:
    fo = 100 * (np.abs((a - mu) / sd) > 3).mean(0); fn = 100 * (np.abs((b - mu) / sd) > 3).mean(0); bad = np.where(fn > fo * 1.5 + 0.2)[0]
    big = np.where(np.abs(b[:, 3:6]).max(0) > mxo)[0]
    if len(bad) or len(big) or not gsame:
        if not gsame: why["グリッパ"] += 1
        for d in bad: why[f"z{int(d)}"] += 1
        for d in big: why[f"最大{int(d) + 3}"] += 1
        by[on.split("__")[0]] += 1
    else: keep[on] = out
Path(sys.argv[2]).write_text(json.dumps(keep))
print(f"一覧 {len(T)}(対 {len(rows)})→ 残す {len(keep)}・抜く {len(rows) - len(keep)}  抜いた理由(z = |z|>3 の割合・最大 = 回転の最大・グリッパ = 切り替えの回数か向きが元と違う。重なりあり) {dict(sorted(why.items()))}  元の束の回転の最大 {[round(float(v), 3) for v in mxo]}  作り手 {dict(by)}")
print("RT_ZFILTER_DONE")

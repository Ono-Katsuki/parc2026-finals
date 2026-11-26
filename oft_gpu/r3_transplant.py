#!/usr/bin/env python3
"""★ 10/30 夜 手本の移植(ユーザーの指示→ 穴を GPU なしで埋める)。記録 records/2026-10-30/r3x.md。
照明・背景・カメラ・ノイズの変種は見た目だけが違い、物理(物の配置・init・ロボット)は同じ。
RIS は腕の出だしだけが違う → --home で先に移植元の初期の手先へ寄せてから再生(collect_dpo の _home_action)。
→ 同じ基タスクのどれかの変種で採点の条件(init 0・seed 42)の成功があれば、その行動列を穴の変種でそのまま再生すれば同じく成功するはず。
   再生は collect_dpo.py の PARC_REPLAY(成否・衝突・300 step・保存は普段と同じ = 本当に成功したものだけが手本、画像は移植先で撮り直し)。
ここでは一覧を作るだけ: 穴(r3holes_T1/T2.txt、不可能の基タスクを除く)のうち見た目のカテゴリで、兄弟の成功がある課題 → {task_id: [元の npz, 0]}。
  元の選び方: 同じカテゴリ優先 → step の短い順 → 手先の行動 jerk の小さい順。--rank r で r 番目の候補(1 回目に失敗した課題を別の元で試す)。
usage: r3_transplant.py $P <tc.json> --gens dgte_i0 tfill_i0 dggv_i0 --holes r3holes_T1.txt r3holes_T2.txt --out <名前> [--rank 0]
  (2 回目は穴を数え直してから --rank 1。1 回目で埋まった課題は穴から消えている)
出力: $P/<名前>.json(PARC_REPLAY)・$P/<名前>.txt(PARC_TASKS)
"""
import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--gens", nargs="+", default=["dgte_i0", "tfill_i0", "dggv_i0"])
ap.add_argument("--holes", nargs="+", default=["r3holes_T1.txt", "r3holes_T2.txt"])
ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--cats", default="", help="移植先のカテゴリ(既定は見た目の 4 つ + Clean)。RIS は --cats 'Robot Initial States' --home")
ap.add_argument("--home", action="store_true", help="先に移植元の初期の手先へ寄せてから再生する(RIS: 腕の出だしだけが違う)")
ap.add_argument("--track", action="store_true", help="再生中も移植元の同じ step の手先へ寄せ続ける(collect_dpo の _track_action)")
ap.add_argument("--tried", nargs="*", default=None, help="既に移植を試した出力(r3gen の下の名前、既定は tpl*_i0 全部)。試した元は飛ばして次の候補へ(rank の代わり。--max-try 回まで)")
ap.add_argument("--max-try", type=int, default=4)
ap.add_argument("--only-re", default="", help="移植先の名前の正規表現(物体配置は邪魔な物を足しただけの _add_N だけが通る: 試験 3/11、配置を変えた _levelN_sampleN は 0/13)")
a = ap.parse_args()
P = Path(a.P)
KIT = Path("/work/kit") if Path("/work/kit").exists() else Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT / "work/teacher"), str(KIT), str(KIT / "work")]
from tv1_common import base_of_name, stem_for, UNSOLV  # noqa: E402

VIS = ("Background Textures", "Light Conditions", "Sensor Noise", "Camera Viewpoints", "Clean")   # Clean = LIBERO-90 の素の課題
DST = tuple(c.strip() for c in a.cats.split(",")) if a.cats else VIS
tc = json.load(open(a.tc))
cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}


def key(t):
    # ★ 同じ物理 = 同じ基タスク(接尾辞を剥がした名前)。RIS(initstate_N≠0)・物体配置は見た目のカテゴリに入らないので VIS で落ちる
    return base_of_name(t)


src = collections.defaultdict(list)
for g in a.gens:
    for f in glob.glob(str(P / "r3gen" / g / "*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        t = m["task_id"]; e = m["episodes"][0]
        if cat.get(t) not in VIS or int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42:
            continue
        if m.get("replay_src"):
            continue   # 移植の産物を元にしない(元は方策・先生が採点の条件で出した成功だけ)
        if not e.get("success") or e.get("collided") or int(e.get("steps") or 999) > 300:
            continue
        src[key(t)].append((int(e["steps"]), float(e.get("jerk") or 0.0), cat[t], f, t))
tried = collections.defaultdict(set)   # task_id → 試した元の npz の名前(成功していれば穴にいないので、ここに残るのは失敗)
for d in (a.tried if a.tried is not None else [x.name for x in (P / "r3gen").glob("tpl*_i0")]):
    for f in glob.glob(str(P / "r3gen" / d / "*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        if m.get("replay_src"):
            tried[m["task_id"]].add(m["replay_src"][0])
holes = []
for h in a.holes:
    holes += [l.strip() for l in open(P / h) if l.strip()]
rep = {}; why = collections.Counter(); per_cat = collections.Counter()
for t in holes:
    c = cat.get(t)
    if c not in DST:
        why[f"移植先のカテゴリでない({c})"] += 1; continue
    if a.only_re and not re.search(a.only_re, t):
        why["名前が --only-re に合わない"] += 1; continue
    if stem_for(t) in UNSOLV:
        why["不可能の基タスク"] += 1; continue
    cands = sorted(src.get(key(t), []), key=lambda x: (x[2] != c, x[0], x[1]))
    if not cands:
        why["兄弟の成功が無い"] += 1; continue
    if len(tried[t]) >= a.max_try:
        why[f"{a.max_try} 回試して失敗"] += 1; continue
    cands = [x for x in cands if Path(x[3]).name not in tried[t]]
    if len(cands) <= a.rank:
        why["試していない元が無い"] += 1; continue
    rep[t] = [cands[a.rank][3], 0] + (["home"] if a.home else []) + (["track"] if a.track else []); per_cat[c] += 1
if a.limit:
    rep = dict(list(rep.items())[: a.limit])
(P / f"{a.out}.json").write_text(json.dumps(rep))
(P / f"{a.out}.txt").write_text("\n".join(rep) + "\n")
print(f"元(採点の条件の成功・見た目のカテゴリ): {sum(len(v) for v in src.values())} 本・基タスク {len(src)}")
print(f"穴 {len(holes)} → 移植の候補 {len(rep)}(rank {a.rank}): {dict(per_cat)}")
print(f"移植できない: {dict(why)}")
print(f"→ {P / a.out}.json / .txt")

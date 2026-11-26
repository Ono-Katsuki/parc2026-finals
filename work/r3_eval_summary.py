#!/usr/bin/env python3
"""10/20 R3 の T3 物差しの集計。成功(done かつ衝突なし)・掴み(物の持ち上げ 3cm 以上)・手先の最接近の中央。
u40 の結果(名前に u40 / u55 を含む)は、手本 0 本の課題(work/evalcfg/t3_u40_nodemo.txt = 課題単位の汎化)と
手本ありの課題(同じ課題・初めて見る配置)に分けて出す。
  venv/bin/python work/r3_eval_summary.py work/logs/t3gv/u55_plain.json work/logs/r3t3_mac/r3t3_9000_u40.json ..."""
import json, statistics, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
nodemo = {l.strip() for l in open(R / "work/evalcfg/t3_u40_nodemo.txt") if l.strip() and not l.startswith("#")}


def summ(rows):
    if not rows:
        return "0 本"
    ok = sum(bool(r["done"]) and not r["collided"] for r in rows)
    lift = sum(float(r.get("obj_lift_max", 0) or 0) > 0.03 for r in rows)
    near = statistics.median(float(r["ee_to_obj_min"]) for r in rows)
    return f"成功 {ok}/{len(rows)}・掴み {lift}・最接近中央 {near * 100:.1f}cm"


for f in sys.argv[1:]:
    rows = json.load(open(f)); name = Path(f).stem
    if "u40" in name or "u55" in name:
        a = [r for r in rows if r["task"] in nodemo]; b = [r for r in rows if r["task"] not in nodemo]
        print(f"{name}: 全体 {summ(rows)}\n    手本 0 本 {len({r['task'] for r in a})} 課題: {summ(a)}\n    手本あり {len({r['task'] for r in b})} 課題: {summ(b)}")
    else:
        print(f"{name}: {summ(rows)}")

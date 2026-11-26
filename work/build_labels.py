#!/usr/bin/env python3
"""収集済み npz に欠けているラベルを、LIBERO-plus の分類表から補完して CSV に出す。

    python work/build_labels.py [プールのディレクトリ=work/pool_pi05] [出力=work/pool_labels.csv]

## なぜ npz を書き換えないか
npz は 1 タスク数 MB で、収集中に開くと書き込みと競合する。
ラベルは task_id で一意に決まるので**サイドカーの CSV で持つ方が安全**で、
収集を止めずに何度でも作り直せる。

## 出所
`LIBERO-plus/libero/libero/benchmark/task_classification.json`
  {"libero_10": [{"name": …, "category": …, "difficulty_level": 1〜5}, …], …}
収集スクリプトが書き出す `compe/t1/T1_TASKS.csv` は difficulty_level を空で埋めるため
（collect_dpo.py が毎回上書きする）、そちらからは取れない。元データはこちらに残っている。
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
LIBERO = Path(os.environ.get("PARC_LIBERO", str(Path.home() / "dev/LIBERO-plus")))
CLS = LIBERO / "libero/libero/benchmark/task_classification.json"


def load_labels() -> dict[str, dict]:
    d = json.load(CLS.open())
    out = {}
    for suite, rows in d.items():
        for r in rows:
            out[r["name"]] = {"suite": suite,
                              "category_official": r.get("category", ""),
                              "difficulty_level": r.get("difficulty_level")}
    return out


def main() -> int:
    pool = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "work/pool_pi05"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "work/pool_labels.csv"
    if not CLS.exists():
        print(f"★ 分類表が無い: {CLS}"); return 1
    lab = load_labels()
    print(f"分類表 {len(lab):,} タスク", flush=True)

    rows, miss = [], []
    for f in sorted(pool.glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        t = m["task_id"]
        L = lab.get(t)
        if L is None:
            miss.append(t); continue
        eps = m["episodes"]
        rows.append({
            "task_id": t,
            "file": f.name,
            "suite": L["suite"],
            # 収集時のカテゴリと分類表のカテゴリは一致するはずだが、確認できるよう両方残す
            "category": m["category"],
            "category_official": L["category_official"],
            # ★ ここが補完したかった列。空なら分類表側の欠損（121 タスクある）
            "difficulty_level": "" if L["difficulty_level"] is None else L["difficulty_level"],
            "n_ep": len(eps),
            "n_success": sum(1 for e in eps if e["success"]),
            "n_collided": sum(1 for e in eps if e.get("collided")),
            # 選抜で使う連続量はタスク単位の代表値（成功エピソードのみ）で持つ
            "jerk_mean": _mean([e["jerk"] for e in eps if e["success"]]),
            "steps_mean": _mean([e["steps"] for e in eps if e["success"]]),
        })

    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]) if rows else ["task_id"])
        w.writeheader(); w.writerows(rows)

    print(f"書き出し {dst}  {len(rows):,} タスク")
    if miss:
        print(f"★ 分類表に無い task_id {len(miss)} 件（例: {miss[0][:60]}）")
    c = Counter(r["difficulty_level"] for r in rows)
    print("難易度の分布: " + "  ".join(
        f"{k if k != '' else '欠損'}:{c[k]}" for k in sorted(c, key=lambda x: (x == "", x))))
    mism = [r for r in rows if r["category"] != r["category_official"]]
    print(f"カテゴリ不一致 {len(mism)} 件" + (f"（例: {mism[0]['task_id'][:50]}）" if mism else ""))
    return 0


def _mean(xs):
    xs = [x for x in xs if x == x]  # NaN を落とす
    return round(float(np.mean(xs)), 3) if xs else ""


if __name__ == "__main__":
    raise SystemExit(main())

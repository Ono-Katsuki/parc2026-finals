#!/usr/bin/env python3
"""掃引の評価で出たロールアウトから、教師データとして使えるものを拾う。

    python work/harvest_sft_eval.py [出力先=work/pool_extra]

## なぜ別ディレクトリなのか
**work/pool_pi05 には絶対に混ぜない。**あそこの holdout 40 タスクの記録は
「ベース π₀.₅ の実測」であり、掃引の対応比較の基準そのもの。
学習後モデルの記録で上書きすると、**比較の基準が消えて掃引が無意味になる。**

## 重複の扱い
同じ 40 タスク × 同じ seed を条件の数だけ繰り返すので、素朴に全部足すと
その 40 タスクだけが重複して過剰に重みを持つ。**タスクごとに 1 本だけ残す。**
選ぶ基準は「成功本数が多い → 成功時 jerk が小さい」の順。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
SRC = R / "work/sft_eval"


def stats(f: Path):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    eps = m["episodes"]
    ok = [e for e in eps if e["success"]]
    j = [e["jerk"] for e in ok if e["jerk"] == e["jerk"]]
    return m["task_id"], len(ok), (sum(j) / len(j) if j else 1e9), len(eps)


def main() -> int:
    dst = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "work/pool_extra"
    if dst.resolve() == (R / "work/pool_pi05").resolve():
        print("★ pool_pi05 には混ぜない。比較の基準が壊れる"); return 1
    runs = sorted(p for p in SRC.glob("*") if p.is_dir())
    if not runs:
        print(f"評価の出力がまだ無い: {SRC}"); return 0

    best: dict[str, tuple] = {}
    n_files = 0
    for run in runs:
        for f in sorted(run.glob("*.npz")):
            n_files += 1
            t, nok, jerk, nep = stats(f)
            key = (nok, -jerk)                      # 成功が多い → jerk が小さい
            if t not in best or key > best[t][0]:
                best[t] = (key, f, run.name, nok, nep, jerk)

    dst.mkdir(parents=True, exist_ok=True)
    kept = tot_ok = tot_ep = 0
    for t, (_, f, run, nok, nep, jerk) in sorted(best.items()):
        if nok == 0:
            continue                                 # 成功 0 のタスクは教師にならない
        shutil.copy2(f, dst / f.name)
        kept += 1; tot_ok += nok; tot_ep += nep
    print(f"走査 {n_files} ファイル / {len(runs)} 条件  →  {len(best)} タスクに集約")
    print(f"採用 {kept} タスク / 成功 {tot_ok} 本（全 {tot_ep} 本）  → {dst}")
    by_run: dict[str, int] = {}
    for t, (_, f, run, nok, nep, jerk) in best.items():
        if nok:
            by_run[run] = by_run.get(run, 0) + 1
    print("採用元の内訳: " + ", ".join(f"{k} {v}" for k, v in sorted(by_run.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

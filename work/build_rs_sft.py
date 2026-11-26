#!/usr/bin/env python3
"""RS-SFT 用の学習データを、採点式で選別して書き出す（CPU のみ）。

    venv/bin/python work/build_rs_sft.py [残す割合=0.5]

前回の RS-SFT は「成功したら採用」だけで選んでいた。今回は
`success × (1 − collision) × 滑らかさ` で順位付けし、上位だけを残す。
採点式そのものが選別基準になるので、学習が最適化対象と一致する。

**タスクごとに層化して取る。**全体で上位を切ると、簡単なタスクばかり残って
タスク網羅性が壊れる（滑らかさ選別の検討で実測した現象。上位 25% を全体で取ると
40 タスク中 3 つが 1 本も残らなかった）。

出力は学習側が (観測, 行動チャンク) を引ける索引だけ。画像は npz に置いたまま参照する。
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
from dpo_data_loader import load_episodes  # noqa: E402

KEEP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
OUT = R / "rs_sft_index.json"


def main() -> int:
    eps = load_episodes(R / "dpo_data")
    ok = [e for e in eps if e.success and not e.collided]
    print(f"全 {len(eps)} 本 → 成功かつ非衝突 {len(ok)} 本")
    if not ok:
        raise SystemExit("★ 採用できるエピソードが無い")

    # タスクごとに層化して上位を取る
    by_task: dict[str, list] = collections.defaultdict(list)
    for e in ok:
        by_task[e.task].append(e)

    kept, dropped_tasks = [], []
    for task, v in by_task.items():
        v.sort(key=lambda e: -e.score())
        n = max(1, int(round(len(v) * KEEP)))     # 各タスク最低 1 本は残す
        kept.extend(v[:n])
        if len(v) > n:
            dropped_tasks.append((task, len(v) - n))

    print(f"上位 {KEEP:.0%} を層化抽出 → {len(kept)} 本 / {len(by_task)} タスク")
    print(f"  タスクが 1 つも消えていないか: "
          f"{'OK' if len(set(e.task for e in kept)) == len(by_task) else '★ 消えた'}")

    s_all = np.array([e.score() for e in ok])
    s_keep = np.array([e.score() for e in kept])
    print(f"  スコア中央値 {np.median(s_all):.4f} → {np.median(s_keep):.4f}")
    sp_all = np.array([e.sparc for e in ok])
    sp_keep = np.array([e.sparc for e in kept])
    print(f"  SPARC 中央値 {np.median(sp_all):+.3f} → {np.median(sp_keep):+.3f}"
          f"（0 に近いほど滑らか）")
    print(f"  平均ステップ {np.mean([e.steps for e in ok]):.0f} → "
          f"{np.mean([e.steps for e in kept]):.0f}")

    cat = collections.Counter(e.category for e in kept)
    print("\n  カテゴリ別の採用数:")
    for k, v in sorted(cat.items(), key=lambda x: -x[1]):
        tot = sum(1 for e in ok if e.category == k)
        print(f"    {k:24s} {v:3d} / {tot:3d}")

    idx = [{"file": str(e.file.relative_to(R)), "idx": e.idx, "task": e.task,
            "instruction": e.instruction, "category": e.category,
            "steps": e.steps, "score": e.score(), "sparc": e.sparc,
            "jerk": e.jerk, "path_len": e.path_len} for e in kept]
    OUT.write_text(json.dumps({"keep_ratio": KEEP, "n": len(idx),
                               "episodes": idx}, ensure_ascii=False))
    print(f"\n保存: {OUT}（{len(idx)} 本の索引。画像は npz に置いたまま）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

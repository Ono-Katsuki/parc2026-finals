#!/usr/bin/env python3
"""軽量評価（22タスク）の結果を base_auto と突き合わせて表にする。

    venv/bin/python work/summarize_light.py

## なぜベースを測り直さないか

`work/eval_base_auto` は **全70タスク・同一seed(42-45)・同一配線(auto)** で取ってある。
軽量評価も同じ seed・同じ配線なので、共通タスクをそのまま対応づけられる。
1条件1時間の測り直しを3回分（3時間）節約できる。

## 検出力について

22タスク×4ep = 88本。**検出できるのは ±6〜7pt 以上の差だけ**。
今回の狙い（Sensor Noise、著者は同経路で +10.7pt）はこの範囲に入る。
それ未満の差は「測れていない」であって「無い」ではない。
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work"))


def agg(d: Path):
    from dpo_data_loader import load_episodes
    o = collections.defaultdict(list)
    try:
        for e in load_episodes(d):
            o[e.task].append(int(e.success))
    except Exception:
        pass
    return o


def main() -> int:
    cat = {r["task_id"]: r["category"]
           for r in csv.DictReader(open(R / "work/eval7/eval_set_7cat.csv"))}
    base = agg(R / "work/eval_base_auto")
    # eval_ckpt_*（低lr）と eval_far_*（高lr）の両方を拾う
    runs = sorted(R.glob("work/eval_ckpt_*")) + sorted(R.glob("work/eval_far_*"))
    if not runs:
        print("評価結果がまだありません")
        return 0
    for d in runs:
        C = agg(d)
        both = [t for t in C if t in base]
        if not both:
            print(f"{d.name}: 共通タスク無し")
            continue
        by = collections.defaultdict(lambda: [0, 0, 0])
        for t in both:
            v = by[cat.get(t, "?")]
            v[0] += len(C[t]); v[1] += sum(base[t]); v[2] += sum(C[t])
        sb = sc = n = 0
        print(f"\n=== {d.name}  共通 {len(both)} タスク ===")
        print(f'{"カテゴリ":<22}{"ベース":>10}{"学習後":>10}{"差":>8}')
        for k, (nn, b, c) in sorted(by.items(), key=lambda x: -(x[1][2] - x[1][1])):
            mark = " ★" if c - b >= 3 else (" ▼" if b - c >= 3 else "")
            print(f'{k:<22}{b}/{nn:<4}{c}/{nn:<6}{(c-b)/nn*100:>+6.0f}pt{mark}')
            sb += b; sc += c; n += nn
        print(f'{"合計":<22}{sb}/{n:<4}{sc}/{n:<6}{(sc-sb)/n*100:>+6.1f}pt')
        # 符号検定（タスク単位）
        w = sum(1 for t in both if sum(C[t]) < sum(base[t]))
        g = sum(1 for t in both if sum(C[t]) > sum(base[t]))
        try:
            from scipy.stats import binomtest
            p = binomtest(g, w + g, 0.5).pvalue if w + g else 1.0
            print(f'  悪化 {w} / 改善 {g} タスク  符号検定 p={p:.2f}'
                  f'{"  ★有意" if p < 0.05 else ""}')
        except Exception:
            print(f'  悪化 {w} / 改善 {g} タスク')
    return 0


if __name__ == "__main__":
    sys.exit(main())

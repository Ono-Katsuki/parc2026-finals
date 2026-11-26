#!/usr/bin/env python3
"""2条件のnpzをタスク別に突き合わせ、勝敗が**特定タスクに支配されていないか**を見る。

## なぜ要るか
F40 で「T1の20タスクセットはモデル選択に使えない」と確定している
(f5 vs x52 を各400本測っても p=1.000、差が `pick_up_the_bbq_sauce_*` 系に支配)。
にもかかわらず 18,000 vs 27,000 の判定を同じセットの160本で行った。
**別seedで符号一致してもこの失敗モードには効かない**(タスク集合が同一なので当然そうなる)。
支配の有無はタスク別の勝敗を見るしかない。

## 使い方(box側で)
  python task_breakdown.py ~/data/parc/results/eval_ck18000_t1 ~/data/parc/results/eval_ck27000_t1
  python task_breakdown.py <A> <B> --extra-a <A2> --extra-b <B2>   # seedブロックを合算
"""
from __future__ import annotations
import argparse, glob, json, os, re
from pathlib import Path
import numpy as np


def load(d: str) -> dict:
    """task_id -> (成功数, 本数)。**meta.episodes が真値**(ログの完了数は使わない)。"""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        eps = m.get("episodes", [])
        ok = sum(1 for e in eps if e.get("success"))
        t = m["task_id"]
        p = out.get(t, (0, 0))
        out[t] = (p[0] + ok, p[1] + len(eps))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--extra-a", default=""); ap.add_argument("--extra-b", default="")
    ap.add_argument("--name-a", default="A"); ap.add_argument("--name-b", default="B")
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    for src, dst in ((x.extra_a, A), (x.extra_b, B)):
        if not src:
            continue
        for t, (ok, n) in load(src).items():
            p = dst.get(t, (0, 0)); dst[t] = (p[0] + ok, p[1] + n)

    keys = sorted(set(A) & set(B))
    miss = (set(A) ^ set(B))
    if miss:
        print(f"★ 片方にしか無いタスク {len(miss)} 件は除外: {sorted(miss)[:2]}")
    print(f"{'task':62s} {x.name_a:>9s} {x.name_b:>9s}  差")
    rows = []
    for t in keys:
        oa, na = A[t]; ob, nb = B[t]
        d = oa / max(na, 1) - ob / max(nb, 1)
        rows.append((d, t, oa, na, ob, nb))
    rows.sort(key=lambda r: -abs(r[0]))
    for d, t, oa, na, ob, nb in rows:
        mark = "★" if abs(d) >= 0.2 else " "
        print(f"{mark}{t[:60]:60s} {oa:3d}/{na:<5d} {ob:3d}/{nb:<5d} {d*100:+5.1f}pt")

    ta = sum(v[0] for k, v in A.items() if k in keys); na = sum(v[1] for k, v in A.items() if k in keys)
    tb = sum(v[0] for k, v in B.items() if k in keys); nb = sum(v[1] for k, v in B.items() if k in keys)
    print(f"\n合計 {x.name_a} {ta}/{na} = {ta/max(na,1)*100:.1f}%  /  "
          f"{x.name_b} {tb}/{nb} = {tb/max(nb,1)*100:.1f}%  差 {(ta/max(na,1)-tb/max(nb,1))*100:+.1f}pt")

    win = sum(1 for r in rows if r[0] > 0); lose = sum(1 for r in rows if r[0] < 0)
    print(f"タスク単位の勝敗: {x.name_a} {win}勝 {lose}敗 {len(rows)-win-lose}分")
    # ★ 公式の集計単位は**タスク**(pipeline/scorer.py:99 が task_score の平均)
    ma = float(np.mean([A[t][0] / max(A[t][1], 1) for t in keys]))
    mb = float(np.mean([B[t][0] / max(B[t][1], 1) for t in keys]))
    print(f"公式と同じタスク平均: {x.name_a} {ma*100:.1f}%  {x.name_b} {mb*100:.1f}%  差 {(ma-mb)*100:+.1f}pt")

    # 支配の検査: 上位1〜3タスクを抜いたら差がどうなるか
    print("\n--- 差が特定タスクに支配されていないか ---")
    for k in (1, 2, 3):
        rest = rows[k:]
        if not rest:
            break
        sa = sum(r[2] for r in rest); ra = sum(r[3] for r in rest)
        sb = sum(r[4] for r in rest); rb = sum(r[5] for r in rest)
        print(f"  差の大きい上位{k}タスクを除くと: "
              f"{sa/max(ra,1)*100:.1f}% vs {sb/max(rb,1)*100:.1f}% "
              f"(差 {(sa/max(ra,1)-sb/max(rb,1))*100:+.1f}pt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

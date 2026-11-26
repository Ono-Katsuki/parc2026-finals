#!/usr/bin/env python3
"""本番スコアからの逆問題。採点式のどの形が実測4点を説明できるかを検定する。

採点式（運営スライド11）:
    Total = (1/N) Σ success_i × (1 − collision_i) × smooth_i
    success = done AND not collided   ← 衝突は success の内側

したがって失敗エピソードの寄与は 0 なので:
    Total = 成功率 × mean(smooth | 成功)

smooth の正規化式は非公開。ここでは「単一指標に全重みを置いた形」を
1 つずつ試し、**スケール1個だけを実測に合わせて**残差を見る。
パラメータ1個・データ4点なので過学習しない検定になる。

★ 比較の基準として「smooth = 定数」も入れる。定数で説明できるなら、
  滑らかさの指標は要らない（＝スコアは成功率だけで決まる）ことになる。

    python fit_formula.py                 # 手元にある評価だけで実行
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent.parent

# 本番リーダーボードの実測（提出して得られた値）
PROD = {
    "eval7_v4":    0.600,
    "eval7_soup":  0.477,
    "eval7_v5":    0.400,
    "eval_base_aa": 0.400,   # π₀.₅ AUTOFIX 系
}
LABEL = {"eval7_v4": "v4", "eval7_soup": "soup", "eval7_v5": "v5", "eval_base_aa": "π₀.₅"}


def scan(d: str):
    rows = []
    for f in glob.glob(str(R / "work" / d / "*.npz")):
        m = np.load(f, allow_pickle=True)["meta"]
        m = m.item() if hasattr(m, "item") else m
        m = json.loads(m) if isinstance(m, (str, bytes, np.str_)) else m
        for e in m["episodes"]:
            rows.append({**e, "task": m["task_id"]})
    return rows


def main() -> int:
    data = {d: scan(d) for d in PROD}
    data = {k: v for k, v in data.items() if v}
    if len(data) < 2:
        print("評価データが 2 つ以上必要です。手元にあるのは:", list(data))
        return 1
    common = set.intersection(*[{r["task"] for r in v} for v in data.values()])
    data = {k: [r for r in v if r["task"] in common] for k, v in data.items()}
    print(f"共通タスク {len(common)} / 各 {len(next(iter(data.values())))} 本")
    print(f"対象モデル: {', '.join(LABEL[k] for k in data)}\n")

    # 成功率と、成功エピソードに限った各指標の平均
    M = {}
    for k, v in data.items():
        s = [r for r in v if r["success"]]
        M[k] = dict(
            succ=float(np.mean([r["success"] for r in v])),
            steps=float(np.mean([r["steps"] for r in s])),
            jerk=float(np.mean([r["jerk"] for r in s])),
            sparc=float(np.mean([abs(r["sparc"]) for r in s])),
            path=float(np.mean([r["path_len"] for r in s])),
        )
    print(f"{'モデル':<8}{'本番':>7}{'成功率':>8}{'步数':>8}{'jerk':>9}{'|SPARC|':>9}{'経路長':>8}")
    for k, m in M.items():
        print(f"{LABEL[k]:<8}{PROD[k]:>7.3f}{m['succ']:>8.1%}{m['steps']:>8.0f}"
              f"{m['jerk']:>9.0f}{m['sparc']:>9.3f}{m['path']:>8.3f}")

    obs = np.array([PROD[k] for k in M])
    succ = np.array([M[k]["succ"] for k in M])

    # smooth の候補形。いずれもパラメータは τ の 1 個だけ
    FORMS = [
        ("smooth = 一定（滑らかさ無関係）", None, lambda x, t: np.full_like(x, t)),
        ("smooth = τ/jerk（比）",          "jerk", lambda x, t: t / x),
        ("smooth = exp(−jerk/τ)",          "jerk", lambda x, t: np.exp(-x / t)),
        ("smooth = 1/(1+jerk/τ)",          "jerk", lambda x, t: 1 / (1 + x / t)),
        ("smooth = τ/步数（比）",           "steps", lambda x, t: t / x),
        ("smooth = τ/|SPARC|（比）",        "sparc", lambda x, t: t / x),
        ("smooth = τ/経路長（比）",          "path", lambda x, t: t / x),
    ]
    print(f"\n{'smooth の形':<32}{'τ':>10}{'RMSE':>8}{'最大残差':>10}  予測値")
    best = []
    for name, key, f in FORMS:
        x = np.ones_like(succ) if key is None else np.array([M[k][key] for k in M])
        # τ を粗く掃引して RMSE 最小を採る（1 パラメータなので過学習しない）
        lo, hi = (1e-3, 3.0) if key is None else (x.min() * 1e-2, x.max() * 1e2)
        grid = np.geomspace(lo, hi, 4000)
        err = [np.sqrt(np.mean((succ * np.clip(f(x, t), 0, 1) - obs) ** 2)) for t in grid]
        i = int(np.argmin(err))
        t = grid[i]
        pred = succ * np.clip(f(x, t), 0, 1)
        best.append((err[i], name, t, pred))
        print(f"{name:<32}{t:>10.3g}{err[i]:>8.4f}{np.max(np.abs(pred-obs)):>10.4f}  "
              + " ".join(f"{LABEL[k]}={p:.3f}" for k, p in zip(M, pred)))

    best.sort()
    print(f"\n★ 最良: {best[0][1]}  RMSE {best[0][0]:.4f}")
    print(f"★ 定数モデル（滑らかさ不要）との比較: "
          f"{[b for b in best if '一定' in b[1]][0][0]:.4f}")
    print("\n注意: モデル数が少ないので、RMSE の差が小さければ判別できていない。")
    print("      本番スコア自体に 1 エピソード分（0.04〜0.08）の量子化とノイズがある。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

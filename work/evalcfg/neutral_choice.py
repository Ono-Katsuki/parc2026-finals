#!/usr/bin/env python3
"""リーダーボードを一切使わず、採点式の構造だけからモデルを選ぶ。

採点式:
    Total = (1/N) Σ success_i × smooth_i        （衝突は success の内側）
    smooth = w1·time + w2·jerk + w3·SPARC + w4·trajectory + w5·rotation

重みは非公開。**特定の重みを仮定する代わりに、重み空間全体で積分する。**
Dirichlet(1,…,1) は単体上の一様分布なので「重みについて完全に無知」を表す。
各サンプルで Total を計算し、**どのモデルが何%の確率で首位になるか**を数える。

★ 正規化式も非公開なので、3 通りの形で同じ計算を回して頑健性を見る。
  形によって結論が変わるなら、それは「決められない」という結果である。

★ rotation は npz に無いので 4 指標で回す。
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent.parent
CAND = {
    "eval7_soup": "soup",
    "eval_base_aa": "π₀.₅",
    "eval_oft_base": "OFT base",
    "eval7_v4": "v4",
    "eval7_v5": "v5",
}
# 小さいほど良い量
KEYS = ["steps", "jerk", "sparc", "path_len"]
JP = {"steps": "time", "jerk": "jerk", "sparc": "SPARC", "path_len": "trajectory"}


def scan(d: str):
    out = []
    for f in glob.glob(str(R / "work" / d / "*.npz")):
        m = np.load(f, allow_pickle=True)["meta"]
        m = m.item() if hasattr(m, "item") else m
        m = json.loads(m) if isinstance(m, (str, bytes, np.str_)) else m
        for e in m["episodes"]:
            out.append({**e, "task": m["task_id"]})
    return out


def main() -> int:
    data = {k: scan(k) for k in CAND}
    data = {k: v for k, v in data.items() if v}
    common = set.intersection(*[{r["task"] for r in v} for v in data.values()])
    data = {k: [r for r in v if r["task"] in common] for k, v in data.items()}
    names = [CAND[k] for k in data]
    print(f"共通タスク {len(common)} / 各 {len(next(iter(data.values())))} 本")
    print(f"候補: {', '.join(names)}\n")

    # 成功エピソードごとの指標を集める（失敗は Total に 0 で寄与）
    succ = np.array([np.mean([r["success"] for r in v]) for v in data.values()])
    raw = {k: np.array([[abs(r[j]) if j == "sparc" else r[j] for j in KEYS]
                        for r in v if r["success"]], float) for k, v in data.items()}
    pool = np.vstack(list(raw.values()))

    FORMS = {
        "min-max（プール全体で 0..1 に）":
            lambda x: 1 - (x - pool.min(0)) / (pool.max(0) - pool.min(0)),
        "比（プール中央値 / 実測、1で頭打ち）":
            lambda x: np.clip(np.median(pool, 0) / x, 0, 1),
        "順位（プール内のパーセンタイル）":
            lambda x: 1 - np.array([[(pool[:, j] < x[i, j]).mean() for j in range(x.shape[1])]
                                    for i in range(len(x))]),
    }

    rng = np.random.default_rng(0)
    W = rng.dirichlet(np.ones(len(KEYS)), 20000)      # 重みについて完全に無知
    print(f"{'正規化の形':<34}" + "".join(f"{n:>11}" for n in names))
    for fname, f in FORMS.items():
        # モデルごとに「成功エピソードの正規化指標」の平均ベクトル
        mu = np.array([f(raw[k]).mean(0) for k in data])      # (models, metrics)
        tot = succ[:, None] * (W @ mu.T).T                    # (models, samples)
        winrate = np.bincount(tot.argmax(0), minlength=len(data)) / W.shape[0]
        print(f"{fname:<34}" + "".join(f"{w:>10.1%}" for w in winrate))

    print(f"\n{'参考: 等重みでの Total':<34}" + "".join(f"{n:>11}" for n in names))
    for fname, f in FORMS.items():
        mu = np.array([f(raw[k]).mean(0) for k in data])
        tot = succ * mu.mean(1)
        print(f"{fname:<34}" + "".join(f"{t:>10.4f}" for t in tot))
    print(f"\n{'成功率':<34}" + "".join(f"{s:>10.1%}" for s in succ))
    return 0


if __name__ == "__main__":
    sys.exit(main())

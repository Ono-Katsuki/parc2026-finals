#!/usr/bin/env python3
"""公式の Total Score に対応する**代理指標**で評価結果を比べる。

    venv/bin/python work/total_proxy.py eval_base_aa eval_oft_base ...

## 公式の定義（運営スライド 11）

```
成功/衝突判定をゲートとして，重みと正規化した指標の積を計算する
  指標: time / jerk / SPARC / trajectory / rotation（正規化式は非公開）
  collision penalty は [0,1] のバイナリ判定
  重みは 1 = w1+w2+w3+w4+w5（重みは非公開）
```

したがって

```
Total = mean_episodes[ gate × Σ w_i x_i ]
        gate = done かつ 衝突なし（= npz の success）。★衝突はここに一度だけ入る
        x_i  = 正規化後の指標（小さいほど良い量を [0,1] に反転して入れる）
```

## ★ 踏んだ誤り: 集計値どうしを掛けた

公式は**エピソード単位の積を平均する**。`success_i` は
`pipeline/rollout.py:242` で既に `done AND not collided` なので、
衝突したエピソードはどのみち 0 になる。実質 `mean(success_i × smooth_i)`。

```
正   mean( success_i × smooth_i )              ← エピソード単位
誤   mean(success) × (1 − mean(collision))     ← 集計値どうしを掛けた
```

誤の方では衝突率の高いモデルが過剰に減点され、**実際に順位が逆転した**。
「OFT は本番推定 0.342 だから不採用」と判断していたが、本番は 0.6 超だった。

なお配布 `pipeline/scorer.py:130` は `overall_score = mean(success)` しか返さないが、
**これは簡略化された公開版**。`evaluate.py:34-41` が秘匿パス
`/workspace/total_score_config.json` を参照しており、本番は重み付き指標で採点される。
成功率のみで判断するのも同じく誤り。

## この代理指標の限界

**重みも正規化式も非公開なので、絶対値は本番と一致しない。**
ここでは等重み・比較対象をプールした min-max 正規化を仮定する。
`rotation` は npz に保存していないので 4 指標で代用する。
**順位の頑健性を見るために、重みを振った感度も出す。**
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
# 小さいほど良い指標（正規化時に反転する）
KEYS = [("steps", "time"), ("jerk", "jerk"), ("sparc", "SPARC"), ("path_len", "trajectory")]


def _meta(f: str) -> dict:
    m = np.load(f, allow_pickle=True)["meta"]
    m = m.item() if hasattr(m, "item") else m
    return json.loads(m) if isinstance(m, (str, bytes, np.str_)) else m


T1_CATS = {"Background Textures", "Light Conditions"}
T2_CATS = {"Sensor Noise", "Camera Viewpoints", "Objects Layout", "Robot Initial States"}


def scan(d: str, track: str = "") -> list[dict]:
    """track="T1"/"T2" でカテゴリを絞る。

    ★ 本選は Track ごとに別モデルを出せるので、合計でなく Track 別に比べる必要がある。
      T1 = Background Textures + Light Conditions
      T2 = Sensor Noise + Camera Viewpoints + Objects Layout + Robot Initial States
    """
    keep = T1_CATS if track == "T1" else T2_CATS if track == "T2" else None
    out = []
    for f in glob.glob(str(R / "work" / d / "*.npz")):
        m = _meta(f)
        if keep is not None and m.get("category") not in keep:
            continue
        for e in m["episodes"]:
            out.append({**e, "task": m["task_id"]})
    return out


def main() -> int:
    args = sys.argv[1:]
    track = ""
    if args and args[0] in ("T1", "T2"):
        track, args = args[0], args[1:]
    names = args
    if len(names) < 2:
        print("2 つ以上の評価ディレクトリを指定してください")
        return 1
    print(f"=== Track {track or '全カテゴリ'} ===")
    data = {n: scan(n, track) for n in names}
    data = {k: v for k, v in data.items() if v}
    # ★★ シードが条件間で違うと対応比較にならない。実測でこれを見落とし、
    #   seed 42-45 と 200-203 を比べて順位を読んでいた（しかも全部誤差の中だった）。
    seeds = {n: sorted({r.get("seed") for r in v}) for n, v in data.items()}
    if len({tuple(v) for v in seeds.values()}) > 1:
        print("★★ 警告: 条件間でシードが違う＝対応比較になっていない")
        for n, v in seeds.items():
            print(f"    {n}: {v}")
        print("    → 独立標本の比較として読むこと。順位を断定しない\n")
    common = set.intersection(*[{r["task"] for r in v} for v in data.values()])
    data = {k: [r for r in v if r["task"] in common] for k, v in data.items()}
    print(f"共通タスク {len(common)} / 各 {len(next(iter(data.values())))} 本\n")

    # 正規化はプール全体で行う（条件間で同じ物差しを使う）
    pool = [r for v in data.values() for r in v]
    rng = {}
    for k, _ in KEYS:
        v = np.array([abs(r[k]) if k == "sparc" else r[k] for r in pool], float)
        rng[k] = (v.min(), v.max())

    def norm(r) -> np.ndarray:
        out = []
        for k, _ in KEYS:
            v = abs(r[k]) if k == "sparc" else r[k]
            lo, hi = rng[k]
            out.append(1.0 - (v - lo) / (hi - lo) if hi > lo else 1.0)   # 小さいほど良い
        return np.array(out)

    print(f'{"":<17}{"成功率":>8}{"time":>7}{"jerk":>7}{"SPARC":>7}{"traj":>7}'
          f'{"★代理Total":>11}')
    base = None
    for n, rows in data.items():
        suc = np.array([r["success"] for r in rows], float)
        X = np.stack([norm(r) for r in rows])              # (N, 4)
        comp = X.mean(1)                                    # 等重み
        tot = float((suc * comp).mean())
        if base is None:
            base = tot
        mx = X.mean(0)
        print(f'{n[:17]:<17}{suc.mean()*100:7.1f}%{mx[0]:7.3f}{mx[1]:7.3f}'
              f'{mx[2]:7.3f}{mx[3]:7.3f}{tot:11.4f}')

    print(f'\n{"":<17}{"対 基線":>10}   ← 本番 0.400 を基線としたときの外挿')
    for n, rows in data.items():
        suc = np.array([r["success"] for r in rows], float)
        comp = np.stack([norm(r) for r in rows]).mean(1)
        tot = float((suc * comp).mean())
        print(f'{n[:17]:<17}{tot/base:9.3f}   推定 {0.400*tot/base:.3f}')

    # ★ 重みを振った感度。順位が重みの仮定で変わるなら、結論は保留すべき
    print("\n=== 重みを振ったときの順位（非公開なので感度を見る） ===")
    scen = {"等重み": [.25, .25, .25, .25], "time偏重": [.7, .1, .1, .1],
            "jerk偏重": [.1, .7, .1, .1], "SPARC偏重": [.1, .1, .7, .1],
            "成功率のみ": None}
    print(f'{"重みの仮定":<14}' + "".join(f'{n[:13]:>14}' for n in data))
    for label, w in scen.items():
        line = f'{label:<14}'
        for n, rows in data.items():
            suc = np.array([r["success"] for r in rows], float)
            if w is None:
                line += f'{suc.mean():14.4f}'
            else:
                comp = np.stack([norm(r) for r in rows]) @ np.array(w)
                line += f'{float((suc*comp).mean()):14.4f}'
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

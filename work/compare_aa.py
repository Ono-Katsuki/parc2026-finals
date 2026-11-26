#!/usr/bin/env python3
"""axis-angle 規約で測った評価どうしを、カテゴリ別＋採点式の3項で突き合わせる。

    venv/bin/python work/compare_aa.py eval_base_aa eval_dpo_1000 ...

## ★ 採点式は「成功率の平均」だけ（2026-08-13 訂正）

配布ハーネスを読み直した結果:

```
pipeline/rollout.py:242   success = bool(done) and not collided
pipeline/scorer.py:130    overall_score = float(overall_success)   ← 成功率の平均
evaluate.py               public_score = mean(overall_score)
```

**`(1 − collision)` の掛け算も滑らかさの掛け算も存在しない。**
`scorer.py` が `total_score` から import しているのは `compute_sparc` と
`load_scoring_config` だけで、衝突率・SPARC・jerk は**報告用メトリクスとして出るだけ**。

以前ここには `Total = success × (1 − collision) × smoothness` と書いてあり、
`suc * (1 - col)` を計算していた。**衝突は success に既に折り込まれているので、
これは二重に罰していた。**衝突率の高いモデル（OFT 33% 対 π₀.₅ 22%）が
不当に沈み、実際に本番と順位が逆転していた。

衝突率と滑らかさは引き続き表示するが、**順位判断に使ってはいけない。**

## 「完遂したが失格」を分けて見る理由

衝突で落ちた本のうち、LIVING_ROOM_SCENE1/2 は **静止していても物体が落下する**
シーン固有の不具合で、max_disp が全て 0.5446m ちょうどになる（24/24 が 0/4）。
これは手が出せないので、回収可能な「軽い接触」と分けて数える。
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
FALL = 0.5446          # LIVING_ROOM の落下アーティファクトの固有値
FALL_TOL = 1e-3


def _meta(f: str) -> dict:
    m = np.load(f, allow_pickle=True)["meta"]
    m = m.item() if hasattr(m, "item") else m
    return json.loads(m) if isinstance(m, (str, bytes, np.str_)) else m


def scan(d: str) -> list[dict]:
    rows = []
    for f in glob.glob(str(R / "work" / d / "*.npz")):
        m = _meta(f)
        for e in m["episodes"]:
            rows.append({**e, "task": m["task_id"], "cat": m["category"]})
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    suc = sum(r["success"] for r in rows) / n
    col = sum(r["collided"] for r in rows) / n
    gated = [r for r in rows if r["collided"] and r["steps"] < 300]
    fall = [r for r in gated if abs(r["max_disp"] - FALL) < FALL_TOL]
    near = [r for r in gated if r not in fall]
    return {"n": n, "suc": suc, "col": col,
            "near": len(near) / n, "fall": len(fall) / n,
            "sparc": float(np.mean([abs(r["sparc"]) for r in rows])),
            "jerk": float(np.mean([r["jerk"] for r in rows])),
            "steps": float(np.mean([r["steps"] for r in rows])),
            # ★ 採点式そのもの。success は既に done∧¬collided なので掛け算しない
            "sc": suc,
            # 参考: 衝突判定を外したとき（本番で collision.enabled=false の可能性を見る）
            "done": float(np.mean([1.0 if r["steps"] < 300 else 0.0 for r in rows]))}


def main() -> int:
    names = sys.argv[1:] or ["eval_base_aa"]
    cat = {r["task_id"]: r["category"]
           for r in csv.DictReader(open(R / "work/eval7/eval_set_7cat.csv"))}
    data = {n: scan(n) for n in names}
    data = {k: v for k, v in data.items() if v}
    if not data:
        print("評価結果がありません")
        return 0
    # 共通タスクだけで比べる（片方が途中でも公平に読める）
    common = set.intersection(*[{r["task"] for r in v} for v in data.values()])
    print(f"共通タスク {len(common)}\n")
    print(f'{"":<16}{"本数":>5}{"★採点式":>9}{"衝突率":>8}'
          f'{"軽い接触":>9}{"落下":>7}{"done率":>8}{"|SPARC|":>8}{"jerk":>7}')
    base = None
    for n, rows in data.items():
        s = summarize([r for r in rows if r["task"] in common])
        if base is None:
            base = s
        print(f'{n[:16]:<16}{s["n"]:5d}{s["suc"]*100:8.1f}%{s["col"]*100:7.1f}%'
              f'{s["near"]*100:8.1f}%{s["fall"]*100:6.1f}%{s["done"]*100:7.1f}%'
              f'{s["sparc"]:8.2f}{s["jerk"]:7.0f}')
    if len(data) > 1:
        print(f'\n{"":<16}{"採点式の比":>11}')
        for n, rows in data.items():
            s = summarize([r for r in rows if r["task"] in common])
            ratio = s["sc"] / base["sc"] if base["sc"] else 0.0
            print(f'{n[:16]:<16}{ratio:11.3f}   推定 {0.400*ratio:.3f}')
    print("\n=== カテゴリ別 成功率 ===")
    cats = sorted({cat.get(t, "?") for t in common})
    print(f'{"カテゴリ":<24}' + "".join(f'{n[:12]:>13}' for n in data))
    for c in cats:
        ts = [t for t in common if cat.get(t) == c]
        line = f'{c:<24}'
        for n, rows in data.items():
            sel = [r for r in rows if r["task"] in ts]
            line += f'{np.mean([r["success"] for r in sel])*100:12.0f}%'
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

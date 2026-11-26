#!/usr/bin/env python3
"""holdout 40 タスクを seed 42-49（8 seed / 320 対）でベースと突き合わせる。

    python work/summarize_8seed.py work/sft_eval/<タグ>

ベースの実測は 2 箇所に分かれている:
    work/pool_pi05    seed 42-45（収集プールに元から入っている）
    work/base_seed46  seed 46-49（この比較のために測り直した）
seed で重複しないので、(task_id, seed) を鍵にすれば素直に結合できる。
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent


def load(pool: Path) -> dict[tuple[str, int], dict]:
    out = {}
    for f in sorted(pool.glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        for e in m["episodes"]:
            out[(m["task_id"], int(e["seed"]))] = e
    return out


def mcnemar(pairs) -> tuple[int, int, float]:
    b01 = sum(1 for b, n in pairs if not b["success"] and n["success"])
    b10 = sum(1 for b, n in pairs if b["success"] and not n["success"])
    k = b01 + b10
    p = 1.0 if k == 0 else min(1.0, 2 * sum(comb(k, i) for i in range(min(b01, b10) + 1)) / 2 ** k)
    return b01, b10, p


def report(title: str, pairs) -> None:
    if not pairs:
        print(f"{title}: 対応する組が無い"); return
    n = len(pairs)
    sb = sum(1 for b, _ in pairs if b["success"]); sn = sum(1 for _, x in pairs if x["success"])
    cb = sum(1 for b, _ in pairs if b.get("collided")); cn = sum(1 for _, x in pairs if x.get("collided"))
    b01, b10, p = mcnemar(pairs)
    # jerk / SPARC は両方が成功した組だけで対応させる
    dj = [x["jerk"] - b["jerk"] for b, x in pairs
          if b["success"] and x["success"] and b["jerk"] == b["jerk"] and x["jerk"] == x["jerk"]]
    print(f"\n{title}  {n} 対")
    print(f"  成功  base {100*sb/n:5.1f}%  new {100*sn/n:5.1f}%   {100*(sn-sb)/n:+.1f}pt")
    print(f"  衝突  base {100*cb/n:5.1f}%  new {100*cn/n:5.1f}%   {100*(cn-cb)/n:+.1f}pt")
    print(f"  McNemar  新のみ成功 {b01} / 基のみ成功 {b10}  不一致 {b01+b10}  "
          f"両側 p={p:.4f}  {'★有意' if p < 0.05 else ''}")
    if len(dj) >= 2:
        m = float(np.mean(dj)); se = float(np.std(dj, ddof=1) / np.sqrt(len(dj)))
        t = m / se if se > 0 else 0.0
        print(f"  対応差 jerk {m:+8.1f} ± {se:.1f} (n={len(dj)}, t={t:+.1f}) "
              f"{'有意' if abs(t) >= 2 else '差なし'}")


def main() -> int:
    new = load(Path(sys.argv[1]))
    base = {**load(R / "work/pool_pi05"), **load(R / "work/base_seed46")}
    keys = sorted(set(base) & set(new))
    if not keys:
        print("★ 突き合わせられる組が 0"); return 1
    pairs = [(base[k], new[k]) for k in keys]
    seeds = sorted({k[1] for k in keys})
    print(f"タスク {len({k[0] for k in keys})} / seed {seeds}")
    report("【全体】", pairs)
    # ★ 42-45 は既に一度使った seed。46-49 は今回が初出＝独立な確認になる
    report("【seed 42-45（既出）】", [(base[k], new[k]) for k in keys if k[1] <= 45])
    report("【seed 46-49（新規・独立）】", [(base[k], new[k]) for k in keys if k[1] >= 46])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

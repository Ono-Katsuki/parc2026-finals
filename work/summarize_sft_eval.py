#!/usr/bin/env python3
"""学習後の π₀.₅ を holdout で回した結果を、ベース π₀.₅ と対応比較する。

    python work/summarize_sft_eval.py work/sft_eval/<タグ> [ベースのプール=work/pool_pi05]

## なぜ対応比較になるか
holdout 40 タスクは収集プールに**ベースの実測が同じ seed（42〜45）で入っている**。
同じタスク・同じ seed なので、タスク単位で突き合わせれば標本の引きの差が消える。
ベースを測り直す必要は無い。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent


def load(pool: Path) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(pool.glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        out[m["task_id"]] = m["episodes"]
    return out


def agg(eps: list[dict]) -> tuple[int, int, int, list[float]]:
    n = len(eps)
    s = sum(1 for e in eps if e["success"])
    c = sum(1 for e in eps if e.get("collided"))
    j = [e["jerk"] for e in eps if e["success"] and e["jerk"] == e["jerk"]]
    return n, s, c, j


def main() -> int:
    new = load(Path(sys.argv[1]))
    base = load(Path(sys.argv[2]) if len(sys.argv) > 2 else R / "work/pool_pi05")
    common = sorted(set(new) & set(base))
    if not common:
        print("★ 突き合わせられるタスクが 0。タスク表が違う可能性がある"); return 1

    tot = {"base": [0, 0, 0, []], "new": [0, 0, 0, []]}
    win = lose = tie = 0
    # ★ jerk / SPARC は「両方が成功した同一 (タスク, seed)」だけで対応させる。
    #   各々の平均を引くと、成功したエピソードの集合が違うぶんの構成効果が混ざる
    #   （監査で指摘。私の集計はここが対応比較になっていなかった）。
    pair_j, pair_sp = [], []
    for t in common:
        for tag, src in (("base", base), ("new", new)):
            n, s, c, j = agg(src[t])
            tot[tag][0] += n; tot[tag][1] += s; tot[tag][2] += c; tot[tag][3] += j
        sb = sum(1 for e in base[t] if e["success"])
        sn = sum(1 for e in new[t] if e["success"])
        win += sn > sb; lose += sn < sb; tie += sn == sb
        bs = {e["seed"]: e for e in base[t] if e["success"]}
        ns = {e["seed"]: e for e in new[t] if e["success"]}
        for sd in sorted(set(bs) & set(ns)):
            for key, acc in (("jerk", pair_j), ("sparc", pair_sp)):
                a_, b_ = ns[sd].get(key), bs[sd].get(key)
                if a_ == a_ and b_ == b_ and a_ is not None and b_ is not None:
                    acc.append(a_ - b_)

    def line(tag):
        n, s, c, j = tot[tag]
        return (f"  {tag:5} {n:4} 本   成功 {100*s/n:5.1f}%   衝突 {100*c/n:5.1f}%   "
                f"成功時 jerk {np.mean(j):6.0f}" if n else f"  {tag}: データ無し")

    print(f"突き合わせ {len(common)} タスク（同一 seed）")
    print(line("base")); print(line("new"))
    db = 100 * tot["base"][1] / tot["base"][0]
    dn = 100 * tot["new"][1] / tot["new"][0]
    # 対応のある二項比較なので、標準誤差はタスク単位の勝ち負けから見る
    n_eff = win + lose
    sig = "" if n_eff == 0 else f"（勝ち {win} / 負け {lose} / 引き分け {tie}）"
    print(f"\n成功率 {dn-db:+.1f}pt   衝突率 {100*tot['new'][2]/tot['new'][0] - 100*tot['base'][2]/tot['base'][0]:+.1f}pt   "
          f"jerk {np.mean(tot['new'][3]) - np.mean(tot['base'][3]):+.0f}")
    print(f"タスク単位 {sig}")
    for name, d in (("jerk", pair_j), ("SPARC", pair_sp)):
        if len(d) < 2:
            continue
        m = float(np.mean(d)); se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        t = m / se if se > 0 else 0.0
        judge = "有意" if abs(t) >= 2 else "差なし"
        print(f"  対応差 {name:5} {m:+8.3f} ± {se:.3f}  (n={len(d)}, t={t:+.1f}) {judge}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""言語接地の選好ペアを、収集済みデータから合成する（CPU のみ・新規ロールアウト不要）。

    venv/bin/python work/build_lang_pairs.py [--min-gap 0.05] [--max 60000]

## なぜ合成できるのか

LIBERO-object は**同一シーンに 10 個の物が同時に置かれ、指示文だけが「どれを取るか」を決める。**
既に成功エピソードを 302 本持っているので、追加のロールアウトなしにペアが作れる。

    観測 O（alphabet_soup エピソードの状態 s）／指示「pick up the alphabet soup ...」
      勝ち: alphabet_soup エピソードがその場面で取った行動
      負け: ketchup エピソードが**状態最近傍で対応する場面**で取った行動

**両方とも「上手な行動」で、違いは向かう先だけ。**したがって選好は言語の理解のみで決まる。

## 通常の成否ペアとの違い

| | 成否ペア | 言語接地ペア |
|---|---|---|
| 負け側 | 失敗（下手・衝突・未到達） | **成功（上手だが対象が違う）** |
| 学ぶこと | 運動の質 | **指示文と対象の対応** |
| 抜け道 | 「滑らかに動け」でも勝てる | **指示を読む以外に勝つ方法が無い** |

成否ペアの負け側は「掴み損ねて往復した荒い軌跡」なので、学習が「滑らかに動け」に流れる余地がある。
言語接地ペアにはそれが無い。

## 「言い換え」では対比にならない

Language Instructions カテゴリは同じタスクの言い換えで、**正解行動が同じ**。
対比になるのは**対象物が違う**場合だけ。

## 出力

`lang_pairs.json` … (勝ちエピソード, ステップ, 負けエピソード, ステップ) の索引。
画像は npz に置いたまま参照する。学習側は `dpo_data_loader.Episode.load_step` で引く。
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
from dpo_data_loader import load_episodes  # noqa: E402

# 「〜を basket に入れる」= LIBERO-object。同一シーンに 10 物体が並ぶ唯一の構造
TARGET_RE = re.compile(r"pick_up_the_(.+?)_and_place_it_in_the_basket")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(R / "dpo_data"))
    p.add_argument("--out", default=str(R / "lang_pairs.json"))
    p.add_argument("--min-gap", type=float, default=0.05,
                   help="勝ちと負けの行動差（位置3軸の平均絶対値）の下限。"
                        "これ未満は対比にならないので捨てる。実測で約 7%% が該当")
    p.add_argument("--steps-per-pair", type=int, default=4,
                   help="1 つのエピソード組から何ステップ抜き出すか")
    p.add_argument("--max", type=int, default=60000)
    p.add_argument("--seed", type=int, default=20260811)
    return p.parse_args()


def main() -> int:
    a = parse()
    eps = load_episodes(Path(a.data))
    ok = [e for e in eps if e.success and not e.collided and TARGET_RE.search(e.task)]
    if not ok:
        raise SystemExit("★ LIBERO-object の成功エピソードが無い")
    by_target: dict[str, list[int]] = collections.defaultdict(list)
    idx_of = {id(e): i for i, e in enumerate(ok)}
    for e in ok:
        by_target[TARGET_RE.search(e.task).group(1)].append(idx_of[id(e)])
    print(f"LIBERO-object の成功エピソード {len(ok)} 本 / 対象物 {len(by_target)} 種")
    for k, v in sorted(by_target.items()):
        print(f"    {k:20s} {len(v):3d} 本")
    if len(by_target) < 2:
        raise SystemExit("★ 対象物が 1 種類しかない。対比が作れない")

    # 状態と行動をメモリに載せる（eef 位置 3 次元 + 行動 7 次元。数 MB）
    xyz, act = [], []
    for e in ok:
        d = np.load(e.file)
        xyz.append(np.ascontiguousarray(d[f"state_{e.idx}"][:, :3]))
        act.append(np.ascontiguousarray(d[f"action_{e.idx}"]))

    rng = np.random.default_rng(a.seed)
    targets = sorted(by_target)
    pairs, dropped = [], 0
    # ★ 対象物の順序対ごとに同数ずつ取る。
    # 単純に上限で打ち切ると、組み合わせを回る順序で偏る
    # （最初の実装では最多 13,543 対 最少 719、10 種のうち 1 種が完全に欠落した）。
    combos = [(x, y) for x in targets for y in targets if x != y]
    quota = max(1, a.max // len(combos))
    print(f"\n対象物の順序対 {len(combos)} 通り × 各 {quota:,} 組 = {len(combos)*quota:,} 組を目標")
    for tx, ty in combos:
        got = 0
        # 引き直しの上限を置く（対象物の位置が近いと差が出ず、無限に落ち続ける）
        for _try in range(quota * 20):
            if got >= quota:
                break
            wi = int(rng.choice(by_target[tx]))
            li = int(rng.choice(by_target[ty]))
            w, l = xyz[wi], xyz[li]
            aw, al = act[wi], act[li]
            si = int(rng.integers(0, len(w)))
            # ★ 状態最近傍で対応づける（成否ペアと同じ規約）
            lj = int(np.argmin(np.linalg.norm(l - w[si], axis=1)))
            gap = float(np.abs(aw[min(si, len(aw) - 1)][:3]
                               - al[min(lj, len(al) - 1)][:3]).mean())
            if gap < a.min_gap:
                dropped += 1
                continue
            pairs.append({"win": wi, "win_step": si, "lose": li, "lose_step": lj,
                          "gap": round(gap, 4), "win_target": tx, "lose_target": ty})
            got += 1
        if got < quota:
            print(f"  ※ {tx} vs {ty}: {got}/{quota} 組しか取れなかった"
                  f"（行動差が {a.min_gap} 以上にならない）")

    g = np.array([p["gap"] for p in pairs])
    print(f"\n生成 {len(pairs):,} 組（行動差 < {a.min_gap} で棄却 {dropped:,} 組 = "
          f"{dropped/max(len(pairs)+dropped,1):.1%}）")
    print(f"  行動差 中央値 {np.median(g):.4f} / 25% 点 {np.percentile(g,25):.4f}")
    tc = collections.Counter(p["win_target"] for p in pairs)
    print(f"  勝ち側の対象物の偏り: 最多 {max(tc.values())} / 最少 {min(tc.values())}"
          f"（{len(tc)} 種）")

    # 学習側が Episode を復元できるよう、エピソードの実体も書き出す
    meta = [{"file": str(e.file.relative_to(R)), "idx": e.idx, "task": e.task,
             "instruction": e.instruction, "steps": e.steps} for e in ok]
    Path(a.out).write_text(json.dumps(
        {"episodes": meta, "pairs": pairs, "min_gap": a.min_gap}, ensure_ascii=False))
    print(f"\n保存: {a.out}（画像は npz に置いたまま参照する）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

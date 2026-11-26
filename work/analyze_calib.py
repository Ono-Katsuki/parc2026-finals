#!/usr/bin/env python3
"""較正: 「劣化で壊れるか」を rollout なしに測れる指標を選ぶ。

    venv/bin/python work/analyze_calib.py [--rollout-only]

## なぜ較正が要るのか

診断指標（埋め込み類似度など）は**相対値しか出さない**。「類似度 0.85 なら壊れている」と
言える根拠が無い。**答えが分かっているケースで指標を試し、当てられなければ捨てる。**

`work/calib_data/` に、同じ素タスク 4 個 × 8 条件（glass sev3/5/7/9 + 他 4 タイプ sev6）の
ロールアウトがある。**成功率が真値**。指標がこの曲線を追えるかを見る。

## 指標は 3 つ。主指標は「行動の差」

| 指標 | 何を見るか | 位置づけ |
|---|---|---|
| **行動の差** `‖a(clean) − a(劣化)‖` | 端から端まで。劣化が下流に伝わったか | **主指標**。解釈が要らない |
| パッチ列の類似度 | 視覚エンコーダの出力（位置情報を保つ） | 局在の切り分け |
| プール後の類似度 | 1 本のベクトルに潰した後 | 参考。**位置情報が消える**ので弱い |

当初はプール後の類似度だけを使う設計だったが、**方策が実際に使うのはパッチ列**であり、
プール後が保たれていても物の位置が特定できなくなっている可能性がある。

## 判定

指標と成功率の **Spearman 相関**を見る。
- |ρ| が高い → その指標で「見えているか」を rollout なしに判定できる（1 条件 40 分 → 1 分）
- |ρ| が低い → **その指標は捨てる。**測れた気になるのが最も危険
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))

import numpy as np  # noqa: E402

TYPE = {1: "motion", 11: "gaussian", 21: "zoom", 31: "fog", 41: "glass"}


def cond_of(task: str) -> tuple[str, int] | tuple[None, None]:
    """task_id 末尾の `_noise_N` から (劣化タイプ, severity) を返す。"""
    m = re.search(r"_noise_(\d+)$", task)
    if not m:
        return None, None
    n = int(m.group(1))
    return TYPE.get(((n - 1) // 10) * 10 + 1), (n - 1) % 10 + 1


def base_of(task: str) -> str:
    return re.sub(r"_noise_\d+$", "", task)


def clean_baseline(pool_dir: Path) -> dict[str, float]:
    """素タスクごとの「劣化なしでの成功率」を収集済みデータから求める。

    **劣化条件下の絶対成功率を目標にしてはいけない。**タスクの難易度と劣化の効果が混ざる。

        cream_cheese  素 74% → glass sev7 75%   劣化の効果 ≒ 0
        alphabet_soup 素 90% → glass sev7 12%   劣化の効果 −78pt

    同じ 75% でも意味が正反対になる。指標が当てるべきは**低下量**であって絶対値ではない。
    """
    from dpo_data_loader import load_episodes
    agg: dict = collections.defaultdict(lambda: [0, 0])
    for e in load_episodes(pool_dir):
        if "_noise_" in e.task:
            continue
        s = _scene(e.task)
        agg[s][0] += int(e.success)
        agg[s][1] += 1
    return {k: v[0] / v[1] for k, v in agg.items() if v[1] >= 4}


_STRIP = re.compile(r"_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$|_light_[^.]*$"
                    r"|_table_\d+$|_tb_\d+$|_add_\d+$|_language_\d+.*$"
                    r"|_level\d+_sample\d+$")


def _scene(task: str) -> str:
    prev = None
    while prev != task:
        prev = task
        task = _STRIP.sub("", task)
    return task


def rollout_table(data_dir: Path) -> dict:
    """較正ロールアウトの成功率を (素タスク, タイプ, severity) 別に集計する。"""
    from dpo_data_loader import load_episodes
    eps = load_episodes(data_dir)
    agg: dict = collections.defaultdict(lambda: [0, 0])
    for e in eps:
        ty, sv = cond_of(e.task)
        if ty is None:
            continue
        agg[(base_of(e.task), ty, sv)][0] += int(e.success)
        agg[(base_of(e.task), ty, sv)][1] += 1
    return agg


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(R / "calib_data"))
    p.add_argument("--metrics", default=str(R / "calib_metrics.json"),
                   help="probe_vision.py が書く指標。無ければロールアウトだけ表示する")
    a = p.parse_args()

    agg = rollout_table(Path(a.data))
    if not agg:
        raise SystemExit("★ 較正データが無い")
    bases = sorted({k[0] for k in agg})
    print(f"素タスク {len(bases)} 個 / 条件 {len(agg)} 件\n")

    # --- glass の severity 曲線 -------------------------------------------
    print("■ glass の severity 曲線（成功率）")
    svs = sorted({k[2] for k in agg if k[1] == "glass"})
    print(f'{"素タスク":34s} ' + " ".join(f"sev{s:<5d}" for s in svs))
    for b in bases:
        row = []
        for s in svs:
            k = (b, "glass", s)
            row.append(f"{agg[k][0]}/{agg[k][1]}" if k in agg else "  -  ")
        print(f"{b[:34]:34s} " + " ".join(f"{v:>8s}" for v in row))
    # 全素タスク合算
    tot = [(s, sum(agg[(b, 'glass', s)][0] for b in bases if (b, 'glass', s) in agg),
            sum(agg[(b, 'glass', s)][1] for b in bases if (b, 'glass', s) in agg))
           for s in svs]
    print(f'{"合算":34s} ' + " ".join(
        f"{k/n:8.0%}" if n else "     -  " for _, k, n in tot))

    # --- 劣化タイプの比較（同一 severity）---------------------------------
    others = sorted({(k[1], k[2]) for k in agg if k[1] != "glass"})
    if others:
        print("\n■ 劣化タイプの比較（同じ severity どうし）")
        print("   glass が特別なのか、severity が高いだけなのかを分ける")
        for ty, sv in others:
            kk = sum(agg[(b, ty, sv)][0] for b in bases if (b, ty, sv) in agg)
            nn = sum(agg[(b, ty, sv)][1] for b in bases if (b, ty, sv) in agg)
            if nn:
                print(f"  {ty:10s} sev{sv:<3d} {kk:3d}/{nn:<3d} = {kk/nn:5.0%}")
        gs = [t for t in tot if t[0] == 6]
        if gs and gs[0][2]:
            print(f"  {'glass':10s} sev6   （未収集。sev5={tot[1][1]}/{tot[1][2]}, "
                  f"sev7={tot[2][1]}/{tot[2][2]} から内挿して比較する）")

    # --- 指標との相関 -----------------------------------------------------
    mp = Path(a.metrics)
    if not mp.exists():
        print(f"\n※ 指標ファイルが無い（{mp.name}）。"
              "probe_vision.py --calib を先に回すと相関まで出る")
        return 0
    met = json.loads(mp.read_text())
    rows = [(m, agg[(m["base"], m["type"], m["sev"])])
            for m in met["conditions"] if (m["base"], m["type"], m["sev"]) in agg]
    if len(rows) < 4:
        print("\n★ 突き合わせできた条件が少なすぎる")
        return 0
    # ★ 目標は「劣化での低下量」。絶対成功率だとタスク難易度と混ざる。
    # 基準は**同じ素タスクで最も無傷だった条件**を使う（タスク内で正規化する）。
    # 収集済みプールから取ると、同じシーンの別摂動（_light_2 / _table_22 …）の平均になり、
    # 較正が使う 1 変種との難易度差がそのまま誤差になる（低下量が負に出る原因だった）。
    best: dict[str, float] = {}
    for (b, ty, sv), (k, n) in agg.items():
        best[b] = max(best.get(b, 0.0), k / n)
    succ = np.array([best[m["base"]] - k / n for m, (k, n) in rows])
    label = "劣化による低下量（タスク内正規化）"
    print(f"\n■ 指標と『{label}』の Spearman 相関（n={len(rows)} 条件）")
    print("   |ρ| が低い指標は捨てる。測れた気になるのが最も危険")

    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    for key, label in [("action_gap", "行動の差（主指標）"),
                       ("patch_sim", "パッチ列の類似度"),
                       ("pool_sim", "プール後の類似度")]:
        if key not in rows[0][0]:
            continue
        v = np.array([m[key] for m, _ in rows], dtype=float)
        rho = spearman(v, succ)
        verdict = "使える" if abs(rho) >= 0.7 else ("弱い" if abs(rho) >= 0.4 else "★ 捨てる")
        print(f"  {label:22s} ρ = {rho:+.3f}   {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

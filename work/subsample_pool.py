#!/usr/bin/env python3
"""プールの npz から 1 タスクあたり K エピソードだけ抜いた版を作る(2026-09-09)。

順方向デモ(pool_human_replay: 25 タスク 1,153 本)をそのまま逆転デモに混ぜると
6 割を占める。文献の推奨は元データ 20〜50%(π0.5 実機で ρ_B=0.2)。
ただし RECALL は「量よりカバレッジ」で狭い replay は有意に劣ると報告(p=0.0345)。
→ **タスクは全部残し、1 タスクあたりの本数を削る**。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=10)
    ap.add_argument("--offset", type=int, default=0, help="先頭でなく offset 番目から(末尾は先頭へ折り返す)。レグごとに別の init を見せる用")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.npz"):
        f.unlink()
    n_task = n_ep = 0
    for f in sorted(Path(a.src).glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        eps = meta.get("episodes", [])
        idx = [(a.offset + j) % len(eps) for j in range(min(a.per_task, len(eps)))] if eps else []
        keep = [i for i in dict.fromkeys(idx) if all(f"{pre}_{i}" in d.files for pre in ("front", "wrist", "state", "action"))]
        # ★ rev_to_dpo は meta の "ep" で配列を引くので、配列と同じく 0 から振り直す(元番号は src_ep に残す)
        new_eps = []
        for j, i in enumerate(keep):
            e2 = dict(eps[i]); e2["src_ep"] = e2.get("ep", i); e2["ep"] = j; new_eps.append(e2)
        pay = {"meta": json.dumps({**meta, "episodes": new_eps}, ensure_ascii=False)}
        for j, i in enumerate(keep):
            for pre in ("front", "wrist", "state", "action"):
                k = f"{pre}_{i}"
                if k in d.files:
                    pay[f"{pre}_{j}"] = d[k]
        np.savez_compressed(out / f.name, **pay)
        n_task += 1
        n_ep += len(keep)
    print(f"  {n_task} タスク / {n_ep} エピソード → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

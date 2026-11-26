#!/usr/bin/env python3
"""LIBERO-plus の学習デモを、採点式と同じ指標で滑らかさ評価する。

    venv/bin/python work/data_smoothness.py

GPU は使わない。videos/*.mp4（15.7GB）は落とさず data/*.parquet（116MB）だけで済む。

狙い: 採点は success × (1−collision) × 滑らかさ である。方策は学習デモを模倣するので、
**デモが荒ければ方策も荒くなる**。デモの滑らかさ分布を見れば、
「データ選別に伸びしろがあるか」が学習を回す前に分かる。

SPARC は pipeline/total_score.py の実装をそのまま使う（採点と同じ量にするため）。
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from pipeline.total_score import compute_sparc  # noqa: E402

DATA = R / "work/data_libero_plus"
DT = 1.0 / 20.0   # meta/info.json の fps=20


def episode_metrics(state: np.ndarray, action: np.ndarray) -> dict:
    """1 エピソードぶんの滑らかさ。state は (T,8)、action は (T,7)。"""
    eef = state[:, :3]                       # エンドエフェクタ位置
    out = {"steps": len(state)}
    if len(state) < 4:
        return out
    # 行動系列のジャーク（方策が直接まねる量）
    a = action[:, :6]                        # グリッパ列は二値なので除く
    j = np.diff(a, n=3, axis=0) / DT ** 3
    out["rms_action_jerk"] = float(np.sqrt((j ** 2).mean()))
    # エンドエフェクタ軌道のジャークと SPARC（採点側の指標に対応）
    ej = np.diff(eef, n=3, axis=0) / DT ** 3
    out["rms_eef_jerk"] = float(np.sqrt((ej ** 2).mean()))
    out["sparc"] = float(compute_sparc(eef, DT))
    out["path_len"] = float(np.linalg.norm(np.diff(eef, axis=0), axis=1).sum())
    return out


def main() -> int:
    files = sorted(glob.glob(str(DATA / "data/**/*.parquet"), recursive=True))
    if not files:
        print("★ parquet が無い"); return 1
    print(f"parquet {len(files)} 件を読む")

    rows = []
    for f in files:
        t = pq.read_table(f, columns=["observation.state", "action", "episode_index", "task_index"])
        d = t.to_pydict()
        ep = np.asarray(d["episode_index"])
        st = np.stack([np.asarray(x, dtype=np.float32) for x in d["observation.state"]])
        ac = np.stack([np.asarray(x, dtype=np.float32) for x in d["action"]])
        ti = np.asarray(d["task_index"])
        # エピソード境界で切る（parquet 内は episode_index 昇順）
        bounds = np.flatnonzero(np.diff(ep)) + 1
        for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(ep)]):
            m = episode_metrics(st[s:e], ac[s:e])
            m["episode"] = int(ep[s]); m["task"] = int(ti[s])
            rows.append(m)
        print(f"  {Path(f).name}: {len(ep)} フレーム / エピソード累計 {len(rows)}")

    ok = [r for r in rows if "sparc" in r and np.isfinite(r["sparc"])]
    print(f"\nエピソード {len(rows)} 件（指標が取れたもの {len(ok)}）")

    def q(key):
        v = np.array([r[key] for r in ok])
        return np.percentile(v, [5, 25, 50, 75, 95]), v

    print(f"\n{'指標':18s} {'p5':>10} {'p25':>10} {'中央値':>10} {'p75':>10} {'p95':>10}")
    for k in ("rms_action_jerk", "rms_eef_jerk", "sparc", "path_len", "steps"):
        if k == "steps":
            v = np.array([r["steps"] for r in ok]); p = np.percentile(v, [5, 25, 50, 75, 95])
        else:
            p, v = q(k)
        print(f"{k:18s} " + " ".join(f"{x:10.3f}" for x in p))

    out = R / "work/data_smoothness.json"
    json.dump({"n_episodes": len(rows), "episodes": ok}, out.open("w"))
    print(f"\n{out} に保存")
    return 0


if __name__ == "__main__":
    sys.exit(main())

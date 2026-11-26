#!/usr/bin/env python3
"""提出物の推論が seed に依存しないことを実測で確認する。

★ 経緯。提出した policy_server.py は「変更不可」領域の /reset を書き換えて
  ハーネスの seed を方策に渡していた。これは規約違反にあたる。
  ただし推論経路に乱数が無ければ出力は変わらないはずで、それをコードの読みではなく
  実測で確定させる。

    python3 test_seed_determinism.py --pkg <展開した提出物>

判定：
  同一観測に対して seed=200 / seed=999 / seed 無し の 3 通りで推論し、
  返る行動チャンクが**ビット単位で一致**すれば seed は出力に影響しない。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
a = ap.parse_args()

PKG = Path(a.pkg).resolve()
sys.path.insert(0, str(PKG / "vendor"))
spec = importlib.util.spec_from_file_location("submitted_policy", PKG / "policy_server.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["submitted_policy"] = mod
spec.loader.exec_module(mod)

print(f"読み込み: {PKG}", flush=True)
policy = mod.MyPolicy()

# 決め打ちの観測を 3 種。零画像だけだと分岐が偏るので乱数画像も混ぜる
rng = np.random.default_rng(12345)
OBS = []
for k in range(3):
    OBS.append({
        "agentview_image": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
        "robot0_eef_pos": rng.normal(0, 0.2, 3).astype(np.float64),
        "robot0_eef_quat": np.array([0.1, 0.2, 0.3, 0.927], np.float64),
        "robot0_gripper_qpos": rng.normal(0, 0.02, 2).astype(np.float64),
    })

TASK = "pick up the black bowl and place it on the plate"
CONDS = [("seed=200", 200), ("seed=999", 999), ("seed なし", None)]

print(f"\n{'観測':<6}" + "".join(f"{n:>14}" for n, _ in CONDS) + f"{'判定':>12}")
all_same = True
for i, obs in enumerate(OBS):
    outs = []
    for _name, sd in CONDS:
        policy.reset(TASK, seed=sd) if sd is not None else policy.reset(TASK)
        outs.append(policy._infer(obs))
    same = all(np.array_equal(outs[0], o) for o in outs[1:])
    all_same &= same
    print(f"{'obs'+str(i):<6}" + "".join(f"{float(o.ravel()[0]):>14.9f}" for o in outs)
          + f"{'完全一致' if same else '★不一致':>12}")
    if not same:
        for j, o in enumerate(outs[1:], 1):
            d = np.abs(outs[0] - o).max()
            print(f"    {CONDS[0][0]} vs {CONDS[j][0]}  最大差 {d:.3e}")

print("\n" + ("★ seed は出力に影響しない（3 観測すべてでビット一致）"
              if all_same else "★★ seed が出力を変えている。規約違反の実害あり"))

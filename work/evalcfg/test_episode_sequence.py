#!/usr/bin/env python3
"""採点ハーネスと同じ呼び出し順序で、提出済み版と修正版の出力を突き合わせる。

    /reset → /act ×N → /reset → /act ×N → …

★ 変更したのは /reset のハンドラだけなので、単発の推論ではなく
  **エピソードをまたぐ連続呼び出し**で一致を確認する必要がある。
  チャンク消費（_chunk / _idx）のリセットが正しく効くかがここで分かる。

    python3 test_episode_sequence.py --port 8300 --out /tmp/seq_A.npy
"""
from __future__ import annotations

import argparse
import json
import urllib.request as u

import msgpack
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--steps", type=int, default=12)   # chunk 8 をまたぐ長さ
a = ap.parse_args()

B = f"http://127.0.0.1:{a.port}"
TASKS = ["pick up the black bowl and place it on the plate",
         "open the top drawer and put the bowl inside",
         "turn on the stove and put the moka pot on it"]

rng = np.random.default_rng(4242)          # 観測列は両版で同一
obs_seq = [[{
    "agentview_image": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
    "robot0_eye_in_hand_image": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
    "robot0_eef_pos": rng.normal(0, 0.2, 3).astype(np.float32),
    "robot0_eef_quat": np.array([0.1, 0.2, 0.3, 0.927], np.float32),
    "robot0_gripper_qpos": rng.normal(0, 0.02, 2).astype(np.float32),
} for _ in range(a.steps)] for _ in range(a.episodes)]

out = []
for ep in range(a.episodes):
    body = {"instruction": TASKS[ep % len(TASKS)], "seed": 200 + ep}   # ハーネスは seed を送る
    u.urlopen(u.Request(B + "/reset", data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"}), timeout=120).read()
    for st in range(a.steps):
        o = obs_seq[ep][st]
        pack = msgpack.packb({k: {"data": v.tobytes(), "dtype": str(v.dtype),
                                  "shape": list(v.shape)} for k, v in o.items()},
                             use_bin_type=True)
        r = u.urlopen(u.Request(B + "/act", data=pack,
                                headers={"Content-Type": "application/x-msgpack"}), timeout=180)
        act = np.frombuffer(msgpack.unpackb(r.read(), raw=False)["data"], dtype=np.float32)
        out.append(act)

arr = np.stack(out)
np.save(a.out, arr)
print(f"{a.episodes} エピソード × {a.steps} ステップ = {len(arr)} 行動を {a.out} に保存")
print(f"  先頭 {arr[0].round(6)}")
print(f"  末尾 {arr[-1].round(6)}")

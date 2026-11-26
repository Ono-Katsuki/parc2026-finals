#!/usr/bin/env python3
"""OFT サーバの A/B 実験用ラッパー（F6/F7）。提出物ではない。

oft/oft_server.py をそのまま import し、act() だけを包む。ノブは既定 OFF:
  PARC_SMOOTH_K=<k>          F6: チャンク継ぎ目の平滑化。前チャンク最終行動と
                             新チャンク先頭 k 步を線形ブレンド(運動6次元のみ)。
                             採点の smooth 項(jerk/SPARC)狙い。成功率を下げないかを対で測る。
  PARC_SLOWNEAR="z:scale"    F7: eef の z が z 未満(机接近)のとき並進を scale 倍。
                             衝突1mmゲート対策。例 "0.98:0.6"

エピソード境界はサーバに通知されないので、eef 位置の瞬間移動(>15cm)で検出して
継ぎ目メモリを破棄する。検出数はログに出す(エピソード数と照合すること)。
"""
import os
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "oft"))
import oft_server  # noqa: E402

SMOOTH_K = int(os.environ.get("PARC_SMOOTH_K", "0"))
_sn = os.environ.get("PARC_SLOWNEAR", "")
SLOW_Z, SLOW_S = (float(x) for x in _sn.split(":")) if _sn else (0.0, 1.0)
ACT_SCALE = float(os.environ.get("PARC_ACT_SCALE", "1.0"))

_seam = {"last": None, "pos": None, "resets": 0, "calls": 0}
_orig_act = oft_server.act


def act(obs):
    a = np.asarray(_orig_act(obs), dtype=np.float32)
    pos = np.asarray(obs["state"], dtype=np.float64)[:3]
    _seam["calls"] += 1
    if _seam["pos"] is not None and np.linalg.norm(pos - _seam["pos"]) > 0.15:
        _seam["last"] = None
        _seam["resets"] += 1
        if _seam["resets"] % 10 == 0:
            print(f"[ab] エピソード境界検出 {_seam['resets']} 回 / {_seam['calls']} calls",
                  flush=True)
    _seam["pos"] = pos

    if SMOOTH_K > 0 and _seam["last"] is not None:
        k = min(SMOOTH_K, len(a))
        for i in range(k):
            w = (i + 1) / (k + 1)          # i=0 が最も前チャンク寄り
            a[i, :6] = w * a[i, :6] + (1 - w) * _seam["last"][:6]
    if SMOOTH_K > 0:
        _seam["last"] = a[-1].copy()

    if SLOW_Z > 0.0:
        z = float(np.asarray(obs["state"], dtype=np.float64)[2])
        if z < SLOW_Z:
            a[:, :3] = np.clip(a[:, :3] * SLOW_S, -1.0, 1.0)
    if ACT_SCALE != 1.0:
        a[:, :3] = np.clip(a[:, :3] * ACT_SCALE, -1.0, 1.0)
    return a.tolist()


oft_server.act = act

if __name__ == "__main__":
    print(f"[ab] SMOOTH_K={SMOOTH_K} SLOWNEAR={_sn or 'off'}", flush=True)
    sys.exit(oft_server.main())

"""★ 11/21 評価結果(collect_dpo の npz の置き場)の読み込み。rt_losers.py の L と同じ(task_id → (採点の成功, done, 衝突, step))。書きかけの本は飛ばす。"""
import json
from pathlib import Path

import numpy as np


def L(d):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        try: m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception: continue
        e = m["episodes"][0]; out[m["task_id"]] = (bool(e["success"]) and not bool(e["collided"]), bool(e["success"]), bool(e["collided"]), int(e["steps"]))
    return out

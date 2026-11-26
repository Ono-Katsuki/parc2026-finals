#!/usr/bin/env python3
"""★ 11/21 手本の置き場(npz)の全部の本について、名前 → task_id・カテゴリ・step 数 の表を作る(ファイル名は途中で切れているので、家族分けは meta の task_id で)。
   usage: demo_meta.py <手本の dir> <出力 json>   印 DEMO_META_DONE"""
import json, sys
from pathlib import Path

import numpy as np

out = {}
for f in sorted(Path(sys.argv[1]).glob("*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); out[f.name] = dict(task_id=m["task_id"], category=m.get("category", ""), steps=int(z["action_0"].shape[0]))
json.dump(out, open(sys.argv[2], "w")); print("DEMO_META_DONE", len(out), sys.argv[2])

"""R1(f5rep 27k)と π の Mac 収集ログから成功率を集計(10/02、ユーザーの指示)。
npz の meta だけ読む(画像は読まない)。success = done AND not collided(採点と同じ定義)。"""
import json, sys, os, re, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
rows = []
for p in ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_pi", "pool_mac_t12_pi_rb"]:
    for f in sorted((R / "work" / p).glob("*.npz")):
        try:
            d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
        except Exception as e:
            print("skip", f.name, e); continue
        for e in m["episodes"]:
            rows.append({"pool": p, "file": f.name, "task": m["task_id"], "cat": m["category"],
                         "base": re.sub(r"_moved$", "", base_of(m["task_id"])), "model": m.get("model_path", ""),
                         "hash": m.get("model_sha256_head", ""), "off": int(m.get("init_off", 0)), "seed0": m.get("seed0"),
                         "seed": e["seed"], "succ": bool(e["success"]), "coll": bool(e["collided"]),
                         "steps": int(e["steps"]), "max_steps": int(m.get("max_steps", 300)),
                         "mtime": os.path.getmtime(f)})
out = R / "work/analysis_1002/collect_rows.json"
out.write_text(json.dumps(rows)); print(len(rows), "rows ->", out)

"""置き場所の入れ替えテストの集計(10/02)。物についていく = 採点上の成功(物の名前で判定)。置き場所についていく = 入れ替えた相手(非対象)が 3cm 以上動いた。"""
import json, re
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
pm = json.loads((R / "work/lang_swap/pos_map.json").read_text())
for cond in ["pos_goal", "pos_basket"]:
    files = sorted((R / f"work/lang_swap/{cond}").glob("*.npz"))
    if not files: continue
    tot = {"物についた": 0, "置き場所についた": 0, "その他": 0}; lines = []
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        a, b = m.get("pos_swap") or pm[m["task_id"]]
        res = []
        for e in m["episodes"]:
            moved = dict(e.get("disp_top3") or [])
            if e["success"]: k = "物についた"
            elif moved.get(b, 0) > 0.03: k = "置き場所についた"
            else: k = "その他"
            tot[k] += 1
            top = (e.get("disp_top3") or [[None, 0]])[0]
            res.append(f"{k[:3]}({e['steps']}步" + (f" {top[0]} {top[1]:.2f}" if top[0] and top[1] > 0.01 else "") + ")")
        task = re.sub(r"_(table|tb)_\d+$", "", m["task_id"]).replace("pick_up_the_", "").replace("_and_place_it_in_the_basket", "→籠")
        lines.append(f"  {task:34s} {a}↔{b}: " + " ".join(res))
    print(f"== {cond}: " + "  ".join(f"{k} {v}" for k, v in tot.items()))
    print("\n".join(lines))

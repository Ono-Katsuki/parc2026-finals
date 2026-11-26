"""指示の差し替えテストの集計(10/02)。場面どおり = 元の対象を籠へ(採点上の成功)、言葉どおり = 指示した物(もう一方の手前)が 10cm 以上動いた。"""
import json, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
CENTER = {"bbq_sauce", "cream_cheese", "orange_juice", "salad_dressing", "tomato_sauce"}
imap = json.loads((R / "work/lang_swap/instr_map.json").read_text())
for cond in ["swap", "ctrl"]:
    files = sorted((R / f"work/lang_swap/{cond}").glob("*.npz"))
    if not files: continue
    tot = {"場面どおり": 0, "言葉どおり": 0, "その他": 0}; lines = []
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        tgt = re.match(r"pick_up_the_(\w+?)_and_place_it_in_the_basket", m["task_id"]).group(1)
        asked = re.match(r"pick up the (.+?) and place", imap[m["task_id"]]).group(1).replace(" ", "_")
        res = []
        for e in m["episodes"]:
            top = e.get("disp_top3") or []
            moved = {k.rsplit("_", 1)[0] if re.search(r"_\d+$", k) else k: v for k, v in top}
            if e["success"]:
                k = "場面どおり"
            elif any(n.startswith(asked) and v > 0.10 for n, v in moved.items()):
                k = "言葉どおり"
            else:
                k = "その他"
            tot[k] += 1
            res.append(f"{k[:2]}({e['steps']}步" + (f" 動いた {top[0][0]} {top[0][1]:.2f}" if top and top[0][1] > 0.01 else "") + ")")
        side = "中央" if tgt in CENTER else "左"
        lines.append(f"  {tgt:18s}(対象 {side}) 指示「{asked if cond == 'swap' else tgt}」: " + " ".join(res))
    n = sum(tot.values())
    print(f"== {cond}: {n} 本  " + "  ".join(f"{k} {v}" for k, v in tot.items()))
    print("\n".join(lines))

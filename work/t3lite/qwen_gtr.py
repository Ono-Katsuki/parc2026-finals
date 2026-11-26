#!/usr/bin/env python3
"""★ 11/11 ベンチ外(gtr・ホーム始まり)の最初の画面に、提出サーバと同じ Qwen 2 本 + 部屋 CNN で答えさせ、mini4 eval の --qwen-json の形で書く(測定専用)。
   usage: qwen_gtr.py out.json   env: LIST(work/evalcfg/t3_gtrh.txt) BDDL(work/t3lite/gtr_bddl) INIT(work/t3_gtr_init_h) SUB(work/t3sub_q)"""
import json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; out = sys.argv[1]; sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M
import numpy as np, torch
SUB = R / os.environ.get("SUB", "work/t3sub_q"); sys.path.insert(0, str(SUB)); import policy_server as PS
P = PS.MyPolicy(); rows = []
names = [l.strip() for l in open(R / os.environ.get("LIST", "work/evalcfg/t3_gtrh.txt")) if l.strip()]
for i, n in enumerate(names):
    bp = (R / os.environ.get("BDDL", "work/t3lite/gtr_bddl")) / f"{n}.bddl"; ip = (R / os.environ.get("INIT", "work/t3_gtr_init_h")) / f"{n}.pruned_init"
    try: sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None)
    except BaseException as e_: print("環境失敗", n[:70], type(e_).__name__, flush=True); continue
    for ep in range(int(os.environ.get("EPS", 2))):   # ★ 11/11 公式の配布課題は init 20 本(EPS=20)
        sc.reset(ep); pk, pl, on = P._ask(np.asarray(sc.o["agentview_image"], np.uint8).copy(), sc.ins if hasattr(sc, "ins") else sc.env.language_instruction)[:3]
        if pk is None: print("答えなし", n[:60], ep, flush=True); continue
        ans = {"pick": [float(v) * 1000 for v in pk]}
        if pl is not None: ans["place"] = [float(v) * 1000 for v in pl]
        op = sc.op(); r = {"task": n, "ep": ep, "obj": sc.obj, "ans": json.dumps(ans), "raw": json.dumps({"object": on}), "pick_xy": float(np.linalg.norm((pk - op)[:2])), "pick_z": float(pk[2] - op[2]), "place_xy": None if (pl is None or sc.tgt is None) else float(np.linalg.norm((pl - sc.tgt)[:2])), "has_place": pl is not None}
        rows.append(r); print(f"[{i+1}/{len(names)}] {n[:56]} ep{ep} 物 {on!r} 掴む点の水平誤差 {r['pick_xy']*100:.1f}cm 置き場 {'-' if r['place_xy'] is None else round(r['place_xy']*100, 1)}", flush=True)
    sc.env.close(); json.dump(rows, open(out, "w"), ensure_ascii=False)
print("QWEN_GTR_DONE", len(rows), flush=True)

#!/usr/bin/env python3
"""★ 11/20 均した再生(寄せつき・開ループ)の本ごとに、梯子の再生(成功した元)との手先のずれと、梯子が終わった瞬間の速さを並べる。
   「終わり際に動いたまま done になった本は、均すと done に届かない」かを確かめるための診断。
   usage: RT_SET=t1 rt_enddiag.py <名前(, 区切り)>"""
import json, os, re, sys
from pathlib import Path

import numpy as np

R = Path("work/t2eval/pte/rt"); SET = os.environ.get("RT_SET", "t2")
P = json.load(open(R / ("pairs_t1.json" if SET == "t1" else "pairs.json")))
rows = []
for n in sys.argv[1].split(","):
    for f in sorted((R / n / "out").glob("*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        src = np.load(R / n / "src" / Path(m["replay_src"][0]).name, allow_pickle=True); sm = json.loads(str(src["meta"]))
        zl = np.load(P[sm["orig"]], allow_pickle=True); el = json.loads(str(zl["meta"]))["episodes"][0]
        s = np.asarray(z["state_0"], float); sl = np.asarray(zl["state_0"], float); k = min(len(s), len(sl)); d = np.linalg.norm(s[:k, :3] - sl[:k, :3], axis=1) * 1000
        v = np.linalg.norm(np.diff(sl[-4:, :3], axis=0), axis=1).mean() * 1000   # 梯子の最後 3 step の速さ(mm/step)
        al = np.asarray(zl["action_0"], float); g = np.sign(al[:, 6]); last_tog = int(np.where(g[1:] != g[:-1])[0][-1] + 1) if (g[1:] != g[:-1]).any() else 0
        rows.append(dict(ok=bool(e["success"]) and not e["collided"], col=bool(e["collided"]), tid=m["task_id"], nl=int(el["steps"]), n=int(e["steps"]), dmax=float(d.max()), dend=float(d[-1]), v=float(v),
                         after=int(el["steps"]) - last_tog, gend=float(g[-1])))
ok = [r for r in rows if r["ok"]]; ng = [r for r in rows if not r["ok"]]
for nm, X in (("成功", ok), ("失敗", ng)):
    if not X: continue
    print(f"{nm} {len(X)} 本: 梯子の終わりの速さ 中央 {np.median([r['v'] for r in X]):.1f} mm/step(3mm 超 {sum(r['v'] > 3 for r in X)})・ずれ 最大の中央 {np.median([r['dmax'] for r in X]):.1f}mm / 終わりの中央 {np.median([r['dend'] for r in X]):.1f}mm"
          f"・最後に指を切り替えてからの step 中央 {np.median([r['after'] for r in X]):.0f}・終わりの指 閉じ {sum(r['gend'] > 0 for r in X)}")
print("速さで分けた成功率:")
for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 99)):
    X = [r for r in rows if lo <= r["v"] < hi]
    if X: print(f"  {lo}〜{hi} mm/step: {sum(r['ok'] for r in X)}/{len(X)}")
if len(sys.argv) > 2:
    for r in sorted(rows, key=lambda r: (r["ok"], r["tid"])): print(f"  {'○' if r['ok'] else '×'} v {r['v']:5.1f} ずれ最大 {r['dmax']:5.1f} 終 {r['dend']:5.1f} 梯子 {r['nl']:3d} → {r['n']:3d} 切替後 {r['after']:3d} {'閉' if r['gend'] > 0 else '開'} {r['tid'][:95]}")

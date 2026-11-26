"""★ 11/21 失敗の本(時間切れ・衝突)を、結果の数字と軌跡で型に分ける(軽い CPU だけ)。
   型(見る前に決めた): 掴めない = 持ち上げ < 2cm / 落とす = 持ち上げ ≥ 2cm・物の移動 < 置き場までの半分 / 置く点の外れ = 運んだが done にならない(物の移動 ≥ 置き場までの半分) / 衝突。
   軌跡からは: 指の切り替えの回数、最初に閉じた step、最後に開いた step、指が閉じている割合、終わり 60 step の手先の動いた長さ。
   usage: fail_scan.py <run 名(fxh の下)>..."""
import json, sys, collections, numpy as np
from pathlib import Path
rows = []
for run in sys.argv[1:]:
    for s in (0, 1):
        for r in json.load(open(f"work/t3lite/fxh/{run}_{s}.json")):
            if r["done"] and not r["collided"]: continue
            f = Path(f"work/t3lite/fxh/{run}_tj/{r['task']}_ep{r['ep']}.npz"); tj = {}
            if f.exists():
                T = np.load(f, allow_pickle=True)["traj"]; g = T[:, 20] > 0; tg = int((np.diff(g.astype(int)) != 0).sum()); P = T[:, :3]
                tj = dict(tog=tg, c0=int(np.argmax(g)) if g.any() else -1, o1=(len(g) - int(np.argmax(g[::-1]))) if g.any() else -1, closed=float(g.mean()), tail=float(np.linalg.norm(np.diff(P[-60:], axis=0), axis=1).sum()), zmax=float(P[:, 2].max() - P[0, 2]))
            d0 = None if r.get("obj0") is None or r.get("tgt0") is None else float(np.linalg.norm(np.array(r["obj0"])[:2] - np.array(r["tgt0"])[:2]))
            kind = "衝突" if r["collided"] else "掴めない" if r["obj_lift_max"] < .02 else "落とす" if d0 is not None and r["obj_moved"] < d0 / 2 else "置く点の外れ" if d0 is not None else "置き場なし"
            rows.append((run, r["task"], r["ep"], r["steps"], kind, r["obj_moved"], r["obj_lift_max"], r["ee_to_obj_min"], r["obj_to_target"], d0, tj))
c = collections.Counter(r[4] for r in rows); print(f"失敗 {len(rows)} 本: {dict(c)}")
for r in sorted(rows, key=lambda r: (r[4], r[1])):
    tj = r[10]; d0 = "  -  " if r[9] is None else f"{100 * r[9]:5.1f}"
    print(f"  {r[4]:6s} {r[0][-4:]} {r[1][:64]:64s} ep{r[2]} step {r[3]:3d} 移動 {100 * r[5]:5.1f} 持ち上げ {100 * r[6]:5.1f} 最接近 {100 * r[7]:4.1f} 置き場まで(終わり) {100 * r[8]:6.1f}(初め {d0}) " + (f"指 {tj['tog']:2d} 回・最初に閉 {tj['c0']:3d}・最後に開 {tj['o1']:3d}・閉 {100 * tj['closed']:3.0f}%・終わり60の動き {100 * tj['tail']:4.1f}cm" if tj else ""))

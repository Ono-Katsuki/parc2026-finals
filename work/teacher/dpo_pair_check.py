"""10/04 ユーザーの指示。work/dpo_pairs/contact_pairs.json の対を数で点検する。"""
import json, collections, sys
from pathlib import Path
import numpy as np
P = json.load(open("work/dpo_pairs/contact_pairs.json"))
EV = Path("work/evalcfg")
RULER = {l.strip() for f in ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt")
         if (EV / f).exists() for l in open(EV / f) if l.strip()}
UNS = [l.strip() for l in open(EV / "unsolvable_base.txt") if l.strip()]
cache = {}
def load(pool, fn):
    k = (pool, fn)
    if k not in cache:
        z = np.load(f"work/{pool}/{fn}", allow_pickle=True); m = json.loads(str(z["meta"]))
        cache[k] = (z, m)
    return cache[k]
rows = []
for p in P:
    (lp, lf, le, lt), (wp, wf, we, wt) = p["l"], p["w"]
    zl, ml = load(lp, lf); zw, mw = load(wp, wf)
    sl, sw = np.asarray(zl[f"state_{le}"]), np.asarray(zw[f"state_{we}"])
    al, aw = np.asarray(zl[f"action_{le}"]), np.asarray(zw[f"action_{we}"])
    cl, cw = al[lt:lt + 8], aw[wt:wt + 8]
    n = min(len(cl), len(cw))
    gl, gw = (np.abs(sl[lt, 7] - sl[lt, 8]) > 0.03), (np.abs(sw[wt, 7] - sw[wt, 8]) > 0.03)
    tl, tw = cl[:n, :3].sum(0), cw[:n, :3].sum(0)
    cos = float(tl @ tw / (np.linalg.norm(tl) * np.linalg.norm(tw) + 1e-9))
    rows.append({"same_task": ml["task_id"] == mw["task_id"], "ee_cm": float(np.linalg.norm(sl[lt, :3] - sw[wt, :3]) * 100),
                 "phase_ok": bool(gl == gw), "act_l1": float(np.abs(cl[:n] - cw[:n]).mean()), "cos": cos,
                 "grip_dis": int((np.sign(cl[:n, 6]) != np.sign(cw[:n, 6])).sum()), "ruler": ml["task_id"] in RULER or mw["task_id"] in RULER,
                 "uns": any(ml["task_id"].startswith(u) for u in UNS), "cat": p["cat"], "task": p["task"], "achieved": p["achieved"],
                 "w_key": (wp, wf, we, wt), "l_ep": (lp, lf, le), "d": p["d"], "tc": p["t_contact"], "lt": lt})
R = rows; n = len(R)
pct = lambda k: 100 * sum(1 for r in R if r[k]) / n
print(f"対 {n}、悪い側のエピソード {len({r['l_ep'] for r in R})}、良い側のフレーム {len({r['w_key'] for r in R})}(1 フレームを最大 {max(collections.Counter(r['w_key'] for r in R).values())} 回使い回し)")
print(f"同じ task_id で組めた {pct('same_task'):.0f}%(残りは同じ基タスクの別変種で代用)")
print(f"物差しの task_id が混入 {sum(r['ruler'] for r in R)} 対、解けない型の基タスク {sum(r['uns'] for r in R)} 対")
print(f"手先の位置の差: 中央 {np.median([r['ee_cm'] for r in R]):.1f}cm、90% 点 {np.percentile([r['ee_cm'] for r in R],90):.1f}cm、5cm 超 {sum(r['ee_cm']>5 for r in R)} 対")
print(f"グリッパの段階(開/閉)が一致 {pct('phase_ok'):.0f}%、8 step の中でグリッパの指令が食い違う step がある {sum(r['grip_dis']>0 for r in R)} 対")
print(f"行動の差(8×7 の L1 平均): 中央 {np.median([r['act_l1'] for r in R]):.3f}、10% 点 {np.percentile([r['act_l1'] for r in R],10):.3f}、90% 点 {np.percentile([r['act_l1'] for r in R],90):.3f}")
print(f"並進の向きの一致(cos): 中央 {np.median([r['cos'] for r in R]):.2f}、逆向き(cos<0)は {sum(r['cos']<0 for r in R)} 対({100*sum(r['cos']<0 for r in R)/n:.0f}%)、ほぼ同じ(cos>0.95)は {sum(r['cos']>0.95 for r in R)} 対")
print("カテゴリ別:", dict(collections.Counter(r["cat"] for r in R).most_common()))
tc = collections.Counter(r["task"] for r in R)
print(f"タスク {len(tc)} 種、多い順:", [(t[:50], c) for t, c in tc.most_common(5)])
bc = collections.Counter(next((s for s in [r['task']] ), '') .split('_view')[0].split('_light')[0].split('_table')[0].split('_tb_')[0][:60] for r in R)
print("基タスク(大まかに)の多い順:", bc.most_common(6))
json.dump([{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in R], open("/tmp/dpo_pair_check.json", "w"))

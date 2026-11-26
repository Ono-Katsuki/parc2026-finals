#!/usr/bin/env python3
"""★ 11/20 最初のコマの点の本当の誤差: 通しの記録(T3_GLOG の pk・pl)を、同じ課題・同じ init の本当の位置(PARC_T3_GT_DUMP の npz)と突き合わせる。
   usage: pk_true.py <fxh の名前> <正解のフォルダ(gt_u40 など)> [何か → 1 本ずつ]"""
import sys, json, numpy as np, os
S = "work/t3lite/fxh/"; A, GT = sys.argv[1:3]; rows = []
for k in (0, 1):
    ga = [g for g in map(json.loads, open(f"{S}{A}_{k}.glog")) if g["nrq"] == 0]; ra = json.load(open(f"{S}{A}_{k}.json")); ra = ra if isinstance(ra, list) else ra.get("rows", ra.get("episodes")); assert len(ga) == len(ra), (len(ga), len(ra))
    for a, r in zip(ga, ra):
        f = f"{GT}/{r['task'][:120]}_ep{r['ep']}.npz"
        if not os.path.exists(f): continue
        w = json.loads(str(np.load(f, allow_pickle=True)["meta"]))["world"]
        e1 = None if a["pk"] is None else float(np.linalg.norm((np.asarray(a["pk"]) - w["obj"])[:2])) * 100; e2 = None if (a["pl"] is None or "tgt" not in w) else float(np.linalg.norm((np.asarray(a["pl"]) - w["tgt"])[:2])) * 100
        rows.append((r["task"], r["ep"], e1, e2, bool(r["done"] and not r["collided"]), None if a["pk"] is None else (a["pk"][2] - w["obj"][2]) * 100))
E = np.array([99 if r[2] is None else r[2] for r in rows]); L = np.array([r[3] for r in rows if r[3] is not None]); ok = np.array([r[4] for r in rows])
print(f"{A}: {len(rows)} 本・成功 {ok.sum()} | 掴む点の本当の水平誤差[cm] 中央 {np.median(E):.1f}・3cm 以内 {(E <= 3).sum()}・6cm 超 {(E > 6).sum()}・20cm 超 {(E > 20).sum()} | 置く点 中央 {np.median(L):.1f}・3cm 以内 {(L <= 3).sum()}・6cm 超 {(L > 6).sum()}・20cm 超 {(L > 20).sum()} / {len(L)}")
for lo, hi in ((0, 3), (3, 6), (6, 20), (20, 1e9)): s = (E > lo) & (E <= hi); print(f"  掴む点 {lo}〜{hi if hi < 1e8 else '∞'}cm: {s.sum()} 本・成功 {ok[s].sum()}")
if len(sys.argv) > 3:
    for r in rows: print(f"  {r[0][:70]:70s} ep{r[1]} 掴 {'-' if r[2] is None else '%.1f' % r[2]} 高 {'-' if r[5] is None else '%+.1f' % r[5]} 置 {'-' if r[3] is None else '%.1f' % r[3]} 成功 {int(r[4])}")

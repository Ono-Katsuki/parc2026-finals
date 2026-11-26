"""★ 11/21 置く点の記録(T3_PLOG: /reset ごとの Qwen の掴む点 pk・置く点 pl[世界座標])を評価の json(本当の物 obj0・置き場 tgt0)と順に突き合わせる。
   置く高さの読みのずれ(pl z − tgt0 z)と、step・成否の関係を見る。usage: plog_join.py <run 名(fxh の下)> [部分文字列]"""
import json, sys, numpy as np
run = sys.argv[1]; sub = sys.argv[2] if len(sys.argv) > 2 else ""
rows = []
for s in (0, 1):
    R = json.load(open(f"work/t3lite/fxh/{run}_{s}.json")); L = [json.loads(l) for l in open(f"work/t3lite/fxh/{run}_{s}.plog") if l.strip()]
    L0 = [l for l in L if not l.get("nrq")]
    if len(L0) != len(R): print(f"★ シャード {s}: 記録 {len(L0)}(聞き直し抜き)・結果 {len(R)} → 数が合わない"); continue
    for r, l in zip(R, L0):
        if l["pl"] is None or l["pk"] is None or r.get("tgt0") is None or r.get("obj0") is None: continue
        ok = bool(r["done"] and not r["collided"]); rows.append((r["task"], r["ep"], ok, r["steps"], l["pl"][2] - r["tgt0"][2], float(np.linalg.norm(np.array(l["pl"][:2]) - np.array(r["tgt0"][:2]))), l["pk"][2] - r["obj0"][2], float(np.linalg.norm(np.array(l["pk"][:2]) - np.array(r["obj0"][:2]))), l["on"]))
print(f"{run}: {len(rows)} 本")
for r in sorted(rows, key=lambda r: (r[0], r[1])):
    if sub in r[0]: print(f"  {r[0][:56]:56s} ep{r[1]} {'○' if r[2] else '×'} {r[3]:3d}  置く 高さ {r[4] * 100:+5.1f} cm・水平 {r[5] * 100:4.1f} cm   掴む 高さ {r[6] * 100:+5.1f}・水平 {r[7] * 100:4.1f}  {r[8]}")
A = np.array([[r[3], r[4] * 100, r[5] * 100] for r in rows if r[2]]); F = np.array([[r[3], r[4] * 100, r[5] * 100] for r in rows if not r[2]])
if len(A) > 5:
    from scipy.stats import spearmanr
    print(f"成功 {len(A)} 本: 置く高さのずれの中央 {np.median(A[:, 1]):+.1f} cm(四分位 {np.percentile(A[:, 1], 25):+.1f}〜{np.percentile(A[:, 1], 75):+.1f})・step との順位相関 高さ {spearmanr(A[:, 0], A[:, 1])[0]:+.2f} 水平 {spearmanr(A[:, 0], A[:, 2])[0]:+.2f}")
    print(f"失敗 {len(F)} 本: 置く高さのずれの中央 {np.median(F[:, 1]):+.1f} cm(四分位 {np.percentile(F[:, 1], 25):+.1f}〜{np.percentile(F[:, 1], 75):+.1f})・水平の中央 {np.median(F[:, 2]):.1f}(成功 {np.median(A[:, 2]):.1f})")

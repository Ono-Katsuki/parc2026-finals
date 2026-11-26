"""10/04 R1 の Mac 走行記録の時間切れ(衝突なしで 300 step)を、対象物を持ち上げたか・行き先に近づいたかで分ける。"""
import glob, json
from collections import Counter
from pathlib import Path
import numpy as np
POOLS = ["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_deep"]
def family(tid):
    if tid.split("_")[0] in ("KITCHEN", "LIVING", "STUDY"): return "libero_10"
    if "basket" in tid: return "object(籠)"
    if tid.startswith("pick_up_the_black_bowl"): return "spatial"
    return "goal"
rows = []
for pool in POOLS:
    for f in sorted(glob.glob(f"{pool}_objpos/*.objpos.npz")):
        src = Path(pool) / Path(f).name.replace(".objpos.npz", ".npz")
        if not src.exists(): continue
        za = np.load(f, allow_pickle=True); ma = json.loads(str(za["meta"].item()))
        zs = np.load(src, allow_pickle=True); ms = json.loads(str(zs["meta"].item()))
        names, kinds = ma["objnames"], ma.get("objkinds", [])
        goal = ma.get("goal") or []
        movers = [g[1] for g in goal if len(g) > 1 and g[1] in names and kinds[names.index(g[1])] == "o"]
        for i, e in enumerate(ma["episodes"]):
            se = ms["episodes"][i]
            if not e.get("ok") or se["success"] or se["collided"]: continue
            P = za[f"objpos_{i}"].astype(np.float64); a = zs[f"action_{i}"]; st = zs[f"state_{i}"]
            g = a[:, 6]; n_close = int(((g[1:] != g[:-1]) & (g[1:] != g[0])).sum())   # 閉じた回数
            lifted = [m for m in movers if (P[:, names.index(m), 2] - P[0, names.index(m), 2]).max() > 0.02]
            # 最後の 60 step の手先の動き(止まっている = 迷い / 行き来)
            tail = st[-60:, :3]; path = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).sum()); net = float(np.linalg.norm(tail[-1] - tail[0]))
            if not movers: kind = "動かす物なし(コンロ・引き出しのみ)"
            elif not lifted: kind = "一度も持ち上げず"
            elif len(lifted) < len(movers): kind = f"{len(lifted)}/{len(movers)} 個だけ持ち上げた"
            else: kind = "全部持ち上げたが置けず"
            rows.append({"fam": family(ms["task_id"]), "kind": kind, "closes": n_close, "tail_path": path, "tail_net": net})
print(f"時間切れ {len(rows)} 本")
for fam in ["spatial", "object(籠)", "goal", "libero_10"]:
    R = [r for r in rows if r["fam"] == fam]
    if not R: continue
    print(f"  {fam}: {len(R)} 本 | " + "  ".join(f"{k} {v}" for k, v in Counter(r["kind"] for r in R).most_common()))
    print(f"      閉じた回数の中央 {np.median([r['closes'] for r in R]):.0f}、3 回以上 {sum(r['closes']>=3 for r in R)} 本 | 最後 60 step の移動 {np.median([r['tail_path'] for r in R])*100:.0f}cm(正味 {np.median([r['tail_net'] for r in R])*100:.0f}cm)")

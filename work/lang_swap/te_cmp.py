"""10/04 予測の平均化(TE)の対応比較: work/eval_te/<name> を基準(--ref、既定は Mac の素の R1 = work/eval_oracle/plain_t2)と
(task, seed) で突き合わせる。成否・衝突・時間切れと、両方成功した本での滑らかさの 5 項目(採点式の time / jerk / SPARC /
trajectory / rotation に対応する手元の生の値。公式の正規化と重みは非公開なので、項目ごとに向きだけ見る)。"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
DT = 0.05
name = sys.argv[1]
REF = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "work/eval_oracle/plain_t2"
NEW = name if "/" in name else f"work/eval_te/{name}"
def load(d):
    out = {}
    for f in glob.glob(f"{d}/*.npz"):
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"].item()))
        for i, e in enumerate(m["episodes"]):
            st = z[f"state_{i}"] if f"state_{i}" in z else None
            out[(m["task_id"], e["seed"])] = (m["category"], e, st)
    return out
def smooth(st):
    p = st[:, :3].astype(np.float64); q = st[:, 3:7].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    jerk = float(np.sqrt((np.diff(p, n=3, axis=0) ** 2).sum(1).mean()) / DT ** 3) if len(p) >= 4 else np.nan
    path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    rot = float((2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))).sum())
    return {"steps": len(p), "jerk": jerk, "sparc": float(compute_sparc(p, DT)), "path": path, "rot": rot}
ref, new = load(REF), load(NEW)
com = sorted(k for k in new if k in ref)
def out(e): return "成功" if e["success"] else ("衝突" if e["collided"] else "時間切れ")
rs = Counter(out(ref[k][1]) for k in com); ns = Counter(out(new[k][1]) for k in com)
gain = [k for k in com if new[k][1]["success"] and not ref[k][1]["success"]]
lost = [k for k in com if ref[k][1]["success"] and not new[k][1]["success"]]
print(f"{NEW.split('/')[-1]} 対 {REF.split('/')[-1]}: 対応 {len(com)} 本 | 基準 {dict(rs)} → 新 {dict(ns)} | 得 {len(gain)} / 失 {len(lost)}")
cg, cl = Counter(new[k][0][:10] for k in gain), Counter(new[k][0][:10] for k in lost)
print("  カテゴリ 得:", dict(cg), " 失:", dict(cl))
both = [k for k in com if ref[k][1]["success"] and new[k][1]["success"] and ref[k][2] is not None and new[k][2] is not None]
if both:
    R = [smooth(ref[k][2]) for k in both]; N = [smooth(new[k][2]) for k in both]
    print(f"  両方成功 {len(both)} 本の滑らかさ(中央値 基準 → 新、新が良い本の数。良い向き: steps・jerk・path・rot は小、sparc は大)")
    for key, better in [("steps", -1), ("jerk", -1), ("sparc", 1), ("path", -1), ("rot", -1)]:
        a = np.array([r[key] for r in R]); b = np.array([n[key] for n in N])
        win = int(((b - a) * better > 1e-12).sum()); lose = int(((b - a) * better < -1e-12).sum())
        print(f"    {key:5s} {np.median(a):9.3f} → {np.median(b):9.3f}  ({np.median(b)/np.median(a):.2f} 倍)  良 {win} / 悪 {lose}")

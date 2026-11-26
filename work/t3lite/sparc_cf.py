"""★ 11/21 SPARC(採点と同じ式 pipeline.total_score.compute_sparc・dt 0.05)が T3 の軌跡の何で決まるかを、軌跡を作り替えて見積もる(運動学だけ。通しの測定ではない = 仮説の材料)。
   作り替え: 止0.1 = 0.1cm/step 未満の step を抜いて詰める / 止0.3 = 0.3cm/step 未満を抜く / 均2 = 位置をガウス σ2 step で均す(長さは同じ) / 待半 = 0.1cm 未満の続きを半分に詰める。
   usage: sparc_cf.py <軌跡の置き場> [<置き場> ...]"""
import numpy as np, json, glob, sys
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
def cut(p, th, half=False):
    d = np.diff(p, axis=0); v = np.linalg.norm(d, axis=1); keep = v >= th
    if half:
        keep = keep.copy(); run = 0
        for i in range(len(v)):
            if v[i] < th:
                run += 1; keep[i] = (run % 2 == 1)
            else: run = 0
    return np.concatenate([p[:1], p[0] + np.cumsum(d[keep], axis=0)])
def gs(p, s):
    k = np.exp(-0.5 * (np.arange(-4 * s, 4 * s + 1) / s) ** 2); k /= k.sum(); pp = np.pad(p, ((len(k) // 2,) * 2, (0, 0)), mode="edge")
    return np.stack([np.convolve(pp[:, i], k, mode="valid") for i in range(3)], 1)
def peaks(v, th=0.003):   # 速さが th を上回る続きの数(= 動く区間の数)
    a = v >= th; return int((a[1:] & ~a[:-1]).sum() + a[0])
R = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"]))
        if not (m["done"] and not m["collided"]): continue
        p = z["traj"][:, :3]; v = np.linalg.norm(np.diff(p, axis=0), axis=1)
        R.append(dict(task=m["task"], ep=m["ep"], n=len(p), s=compute_sparc(p, .05), c1=compute_sparc(cut(p, .001), .05), c3=compute_sparc(cut(p, .003), .05), g2=compute_sparc(gs(p, 2.0), .05),
                      h1=compute_sparc(cut(p, .001, True), .05), n1=int((v < .001).sum()), n3=int((v < .003).sum()), pk=peaks(v)))
A = lambda k: np.array([r[k] for r in R], float)
print(f"成功 {len(R)} 本  SPARC 中央: 実測 {np.median(A('s')):.3f}・止0.1 抜き {np.median(A('c1')):.3f}・止0.3 抜き {np.median(A('c3')):.3f}・待半 {np.median(A('h1')):.3f}・均2 {np.median(A('g2')):.3f}")
print(f"  1 本ごとの差の中央: 止0.1 {np.median(A('c1') - A('s')):+.3f}・止0.3 {np.median(A('c3') - A('s')):+.3f}・待半 {np.median(A('h1') - A('s')):+.3f}・均2 {np.median(A('g2') - A('s')):+.3f}")
print(f"  step 中央 {np.median(A('n')):.0f}・0.1cm 未満の step 中央 {np.median(A('n1')):.0f}・0.3cm 未満 {np.median(A('n3')):.0f}・動く区間の数 中央 {np.median(A('pk')):.0f}")
from scipy.stats import spearmanr
for k, nm in (("n", "step"), ("n1", "0.1cm 未満の step"), ("n3", "0.3cm 未満の step"), ("pk", "動く区間の数")):
    print(f"  ρ(SPARC, {nm}) = {spearmanr(A('s'), A(k))[0]:+.2f}")
for lo, hi in ((0, 2), (3, 3), (4, 4), (5, 5), (6, 99)):
    s = [r["s"] for r in R if lo <= r["pk"] <= hi]
    if s: print(f"  動く区間 {lo}〜{hi}: {len(s)} 本 SPARC 中央 {np.median(s):.3f}")

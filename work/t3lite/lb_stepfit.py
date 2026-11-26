# T3 の LB の点(×8)を「成功した本の係数の和」として、係数 = b - a*step の直線で説明できるかを総当たりで見る(仮説の点検)
import itertools, numpy as np
D = {"11/11": ([197, 121], 0.0509 * 8), "11/14": ([140, 149, 278], 0.05413 * 8), "11/15": ([141, 177], 0.036 * 8),
     "11/17": ([140, 146, 245, 131], 0.11109 * 8), "11/20": ([154], 0.04222 * 8), "11/21": ([141, 221, 228], 0.09077 * 8)}
def best(c):
    tot = 0; pick = {}
    for k, (s, y) in D.items():
        cand = []
        for r in range(1, len(s) + 1):
            for sub in itertools.combinations(range(len(s)), r):
                cand.append((abs(sum(c(s[i]) for i in sub) - y), [s[i] for i in sub]))
        e, sub = min(cand); tot += e * e; pick[k] = (sub, e, sorted(cand)[1] if len(cand) > 1 else None)
    return tot, pick
res = []
for a in np.arange(0.0, 0.0040001, 0.00005):
    for b in np.arange(0.20, 1.0001, 0.005):
        t, p = best(lambda s: max(0.0, b - a * s)); res.append((t, a, b))
res.sort()
print("直線の当てはめ 上位:")
for t, a, b in res[:6]: print(f"  a={a:.5f}/step  b={b:.3f}  RMS={np.sqrt(t / len(D)):.4f}  係数 120→{b-a*120:.3f} 150→{b-a*150:.3f} 180→{b-a*180:.3f} 225→{b-a*225:.3f}")
t, a, b = res[0]; _, p = best(lambda s: max(0.0, b - a * s))
for k, (sub, e, nx) in p.items(): print(f"  {k}: 成功と読む本 {sub}  誤差 {e:.4f}  次点 {nx[1]} 誤差 {nx[0]:.4f}" if nx else f"  {k}: {sub} 誤差 {e:.4f}")
# 比べる相手: 係数が step によらず一定
rc = sorted((best(lambda s: c)[0], c) for c in np.arange(0.10, 0.60, 0.002))[0]
_, p = best(lambda s: rc[1]); print(f"一定の係数 c={rc[1]:.3f}  RMS={np.sqrt(rc[0] / len(D)):.4f}  ", {k: (v[0], round(v[1], 3)) for k, v in p.items()})
# 傾きを 0 に近い所に縛ったとき(a <= 0.0008)の最良
r2 = [r for r in res if r[1] <= 0.0008][0]; print(f"傾きの小さい直線(a<=0.0008) a={r2[1]:.5f} b={r2[2]:.3f} RMS={np.sqrt(r2[0] / len(D)):.4f}")

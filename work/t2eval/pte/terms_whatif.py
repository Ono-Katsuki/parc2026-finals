"""★ 11/10 採点の項目(time / jerk / SPARC / 経路 / 姿勢)が、記録済みの軌道をあとから加工したらどう動くかの見積もり(sim なし)。
usage: python terms_whatif.py <res dir> [<res dir> ...]"""
import numpy as np, json, glob, sys, math
sys.path.insert(0, '/Users/USER/dev/PARC2026_final')
from pipeline.total_score import compute_sparc
from scipy.ndimage import gaussian_filter1d
def terms(p, q=None):
    j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05**3, axis=1)
    d = dict(steps=len(p), aj=j.mean(), rj=math.sqrt((j**2).mean()), cpl=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), sp=compute_sparc(p, 0.05))
    if q is not None:
        q = q / np.linalg.norm(q, axis=1, keepdims=True); d['opl'] = (2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum()
    return d
def fc(p):
    v = np.linalg.norm(np.gradient(p, 0.05, axis=0), axis=1); n = len(v); nfft = int(2 ** np.ceil(np.log2(n)) * 4)
    m = np.abs(np.fft.rfft(v, n=nfft)); f = np.fft.rfftfreq(nfft, d=0.05); m = m / m.max(); return float(f[np.where(m >= 0.05)[0][-1]])
def resample(p, s):   # 同じ経路を s 倍の速さでなぞる
    t = np.arange(len(p)); t2 = np.arange(0, len(p) - 1, s); return np.stack([np.interp(t2, t, p[:, k]) for k in range(p.shape[1])], 1)
for d in sys.argv[1:]:
    R = []
    for f in sorted(glob.glob(d + '/*.npz')):
        z = np.load(f, allow_pickle=True); e = json.loads(str(z['meta']))['episodes'][0]
        if not (e['success'] and not e['collided']): continue
        s = z['state_0']; p = s[:, :3]; q = s[:, 3:7]
        r = {'base': terms(p, q), 'fc': fc(p)}
        v = np.linalg.norm(np.diff(p, axis=0), axis=1); r['idle'] = float((v < 0.001).mean()); r['vmax'] = float(v.max()); r['vmed'] = float(np.median(v))
        for sg in (1, 2, 3): r[f'g{sg}'] = terms(gaussian_filter1d(p, sg, axis=0, mode='nearest'))
        for sc in (0.7, 0.85, 1.2): r[f's{sc}'] = terms(resample(p, sc))
        R.append(r)
    md = lambda k, t: float(np.median([r[k][t] for r in R]))
    print(d.split('/')[-1], '成功', len(R), f"| fc 中央 {np.median([r['fc'] for r in R]):.2f}Hz 10Hz に張り付き {np.mean([r['fc'] >= 9.9 for r in R]):.0%} | 止まっている step(<1mm) {np.median([r['idle'] for r in R]):.0%} | 1 step の移動 中央 {1000*np.median([r['vmed'] for r in R]):.1f}mm 最大 {1000*np.median([r['vmax'] for r in R]):.1f}mm")
    for k in ['base', 'g1', 'g2', 'g3', 's0.7', 's0.85', 's1.2']:
        print(f"  {k:6s}", ' '.join(f"{t} {md(k, t):7.3f}" for t in ['steps', 'aj', 'rj', 'cpl', 'sp']), f"opl {md('base','opl'):.3f}" if k == 'base' else '')

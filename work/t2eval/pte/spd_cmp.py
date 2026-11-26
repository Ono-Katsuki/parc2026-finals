"""★ 11/10 2 つの結果ディレクトリを課題ごとの対で比べる: 成功・衝突・step と、両方成功の本の採点項目(手先 jerk avg/rms・関節 jerk・経路・姿勢・SPARC)の中央値。
usage: python spd_cmp.py <A dir> <B dir>"""
import numpy as np, json, glob, os, sys, math
sys.path.insert(0, '/Users/USER/dev/PARC2026_final')
from pipeline.total_score import compute_sparc
def M(f):
    z = np.load(f, allow_pickle=True); e = json.loads(str(z['meta']))['episodes'][0]; s = z['state_0']; p = s[:, :3]
    j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05**3, axis=1); q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    d = dict(ok=bool(e['success']) and not bool(e['collided']), col=bool(e['collided']), steps=e['steps'], aj=j.mean(), rj=math.sqrt((j**2).mean()),
             cpl=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), opl=(2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum(), sp=compute_sparc(p, 0.05))
    for k in z.files:
        if 'joint' in k and z[k].ndim == 2 and z[k].shape[1] == 7 and len(z[k]) > 4:
            jj = np.linalg.norm(np.diff(z[k], 3, axis=0) / 0.05**3, axis=1); d['jaj'] = jj.mean(); d['jpl'] = np.linalg.norm(np.diff(z[k], axis=0), axis=1).sum(); break
    return d
a, b = sys.argv[1:3]
key = os.path.basename
A = {key(f): M(f) for f in glob.glob(a + '/*.npz')}; B = {key(f): M(f) for f in glob.glob(b + '/*.npz')}
c = sorted(set(A) & set(B)); s = [k for k in c if A[k]['ok'] and B[k]['ok']]
print(f"{os.path.basename(a)} vs {os.path.basename(b)}: 対 {len(c)}  成功 {sum(A[k]['ok'] for k in c)} vs {sum(B[k]['ok'] for k in c)}  衝突 {sum(A[k]['col'] for k in c)} vs {sum(B[k]['col'] for k in c)}"
      f"  A だけ成功 {sum(A[k]['ok'] and not B[k]['ok'] for k in c)}  B だけ成功 {sum(B[k]['ok'] and not A[k]['ok'] for k in c)}")
for k in ['steps', 'aj', 'rj', 'jaj', 'jpl', 'cpl', 'opl', 'sp']:
    u = [x for x in s if k in A[x] and k in B[x]]
    if u:
        ma, mb = np.median([A[x][k] for x in u]), np.median([B[x][k] for x in u]); print(f"  {k:5s} {ma:8.3f} vs {mb:8.3f}  ({(ma / mb - 1) * 100:+.1f}%)  n {len(u)}")
for k in c: print(f"    {k[:70]:70s} {'○' if A[k]['ok'] else '×'}{A[k]['steps']:4d}  {'○' if B[k]['ok'] else '×'}{B[k]['steps']:4d}")

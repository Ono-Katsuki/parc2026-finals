"""T2 の見た目の変種(ノイズ・カメラ)と RIS の手本は、同じ基タスクの典型の軌道からどれだけずれているか(T1 の 24k で 4cm 以上ずれた手本は成功 62% vs 91%)。"""
import json, glob, sys, collections, os
import numpy as np
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import base_of_name
P = '/home/katsuki-ono/data/parc/'
cat = {r['name']: r['category'] for rows in json.load(open('/work/kit/work/evalcfg/tc.json')).values() for r in rows}
VIS = ('Background Textures', 'Light Conditions', 'Sensor Noise', 'Camera Viewpoints')
T2 = ('Robot Initial States', 'Sensor Noise', 'Camera Viewpoints', 'Objects Layout')
def rs(p, n=40):
    t = np.linspace(0, len(p) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(p) - 1); w = (t - i)[:, None]
    return p[i] * (1 - w) + p[j] * w
best = {}; vis = collections.defaultdict(list)
skip = {'_smooth_src', 'evr1gv_i0'}
for d in sorted(glob.glob(P + 'r3gen/*')):
    dn = os.path.basename(d)
    if dn in skip or '90' in dn or dn.endswith('sel') or dn.startswith('tchr') or dn == 'dgte_t1m200':
        continue
    for f in glob.glob(d + '/*.npz'):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z['meta'])); e = m['episodes'][0]
        except Exception:
            continue
        t = m['task_id']; c = cat.get(t)
        if c is None or int(m.get('init_off') or 0) != 0 or not e.get('success') or e.get('collided'):
            continue
        s = np.asarray(z['state_0'], np.float64)
        if len(s) >= 300 or len(s) < 4:
            continue
        ej = float(np.linalg.norm(np.diff(s[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        rec = (rs(s[:, :3]), len(s), ej, dn, f)
        if c in VIS:
            vis[base_of_name(t)].append((t, rec))
        if c in T2:
            k = (0 if dn.startswith('ppds') else 1, ej)
            if t not in best or k < best[t][0]:
                best[t] = (k, rec)
med = {}
for b, xs in vis.items():
    A = np.stack([r[0] for _, r in xs]); D = np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1)
    k = int(D.sum(1).argmin()); med[b] = A[k]
    near = [i for i in range(len(xs)) if D[k, i] < 0.01]
    j = min(near, key=lambda i: (xs[i][1][1], xs[i][1][2]))
    med[b] = (A[k], xs[k][1], xs[j][1], len(xs), float(np.median(D[k])))
print(f'見た目の群 {len(vis)}')
for c in T2:
    ts = [t for t in best if cat[t] == c]
    dev = []
    for t in ts:
        b = base_of_name(t)
        if b not in med:
            dev.append(np.nan); continue
        p = best[t][1][0]
        if c == 'Robot Initial States':   # 出だしが違うので後ろ半分で比べる
            dev.append(float(np.linalg.norm(p[20:] - med[b][0][20:], axis=-1).mean()) * 100)
        else:
            dev.append(float(np.linalg.norm(p - med[b][0], axis=-1).mean()) * 100)
    d = np.array(dev); ok = ~np.isnan(d)
    st = np.array([best[t][1][1] for t in ts])
    print(f'{c}: {len(ts)} 課題・群なし {int((~ok).sum())}・典型からのずれ 中央 {np.nanmedian(d):.1f}cm・2cm 以上 {int((d[ok] >= 2).sum())}・4cm 以上 {int((d[ok] >= 4).sum())}・長さ 中央 {np.median(st):.0f}・200 以上 {int((st >= 200).sum())}')
print('基タスクの典型(medoid)と、典型 1cm 以内で最短の手本:')
for b, (_, r0, r1, n, sp) in sorted(med.items(), key=lambda kv: -kv[1][3])[:40]:
    print(f'  {n:4d} 本・広がり {sp*100:.1f}cm・medoid {r0[1]} step jerk {r0[2]:.2f} ({r0[3]})・最短 {r1[1]} step jerk {r1[2]:.2f} ({r1[3]})  {b[:70]}')

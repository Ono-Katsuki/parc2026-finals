import json, glob, sys, collections, os
import numpy as np
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import base_of_name
P = '/home/katsuki-ono/data/parc/'
cat = {r['name']: r['category'] for rows in json.load(open('/work/kit/work/evalcfg/tc.json')).values() for r in rows}
VIS = ('Background Textures', 'Light Conditions', 'Sensor Noise', 'Camera Viewpoints')
def rs(p, n=40):
    t = np.linspace(0, len(p) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(p) - 1); w = (t - i)[:, None]
    return p[i] * (1 - w) + p[j] * w
for B in sys.argv[1:]:
    xs = []
    for d in sorted(glob.glob(P + 'r3gen/*')):
        dn = os.path.basename(d)
        if dn in ('_smooth_src', 'evr1gv_i0', 'tplcan_i0') or '90' in dn or dn.endswith('sel') or dn.startswith('tchr') or dn == 'dgte_t1m200':
            continue
        for f in glob.glob(d + '/*.npz'):
            if not os.path.basename(f).startswith(B[:40]):
                continue
            try:
                z = np.load(f, allow_pickle=True); m = json.loads(str(z['meta'])); e = m['episodes'][0]
            except Exception:
                continue
            t = m['task_id']
            if base_of_name(t) != B or cat.get(t) not in VIS or not e.get('success') or e.get('collided'):
                continue
            s = np.asarray(z['state_0'], np.float64)
            if len(s) >= 300:
                continue
            src = (m.get('replay_src') or e.get('replay_src') or '')
            xs.append((rs(s[:, :3]), len(s), dn, cat[t], str(src)[:40]))
    A = np.stack([x[0] for x in xs]); D = np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1)
    # 2 つの塊(k-medoids、反復 10 回)
    c = [int(D.sum(1).argmin())]; c.append(int(D[c[0]].argmax()))
    for _ in range(10):
        lab = D[:, c].argmin(1)
        c = [int(np.flatnonzero(lab == k)[D[np.ix_(lab == k, lab == k)].sum(1).argmin()]) for k in range(2)]
    lab = D[:, c].argmin(1)
    print(f'== {B[:80]}: {len(xs)} 本・長さ 中央 {np.median([x[1] for x in xs]):.0f}')
    for k in range(2):
        ii = np.flatnonzero(lab == k)
        print(f'  塊 {k}: {len(ii)} 本・代表 {xs[c[k]][1]} step ({xs[c[k]][2]})・長さ 中央 {np.median([xs[i][1] for i in ii]):.0f}・最短 {min(xs[i][1] for i in ii)}'
              f'・作り手 {dict(collections.Counter(xs[i][2] for i in ii).most_common(5))}・カテゴリ {dict(collections.Counter(xs[i][3] for i in ii))}')
    print(f'  2 つの代表の距離 {D[c[0], c[1]]*100:.1f}cm')

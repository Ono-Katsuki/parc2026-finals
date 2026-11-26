"""T1 の暗記の失敗は、同じ物理(基タスク)の兄弟と違う軌道の手本に寄っているか。usage: r3hetero.py [results の下の置き場 = r3_r3t1mc24000_memE]"""
import json, glob, sys, collections, os
import numpy as np
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import base_of_name
P = '/home/katsuki-ono/data/parc/'
cat = {r['name']: r['category'] for rows in json.load(open('/work/kit/work/evalcfg/tc.json')).values() for r in rows}
T1 = ('Background Textures', 'Light Conditions')
pools = ['dgte_i0', 'tfill_i0', 'dggv_i0'] + sorted(os.path.basename(d) for d in glob.glob(P + 'r3gen/tpl*_i0') if '90' not in os.path.basename(d) and not os.path.basename(d).startswith('tplcan'))   # ★ r3t1m の起動後に作った典型移植は学習に入っていない
demos = collections.defaultdict(list)
def rs(p, n=40):
    t = np.linspace(0, len(p) - 1, n); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(p) - 1); w = (t - i)[:, None]
    return p[i] * (1 - w) + p[j] * w
for g in pools:
    for f in glob.glob(P + 'r3gen/' + g + '/*.npz'):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z['meta'])); e = m['episodes'][0]
        except Exception:
            continue
        t = m['task_id']
        if cat.get(t) not in T1 or not e.get('success') or e.get('collided'):
            continue
        s = np.asarray(z['state_0'], np.float64)
        if len(s) >= 300 or len(s) < 4:
            continue
        demos[t].append((g, rs(s[:, :3]), len(s), e.get('replay_src') or m.get('replay_src')))
grp = collections.defaultdict(list)
for t, ds in demos.items():
    grp[base_of_name(t)].append(t)
med = {}; spread = {}
for b, ts in grp.items():
    X = [d[1] for t in ts for d in demos[t]]
    if len(X) == 1:
        med[b] = X[0]; spread[b] = 0.0; continue
    A = np.stack(X); D = np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1)
    k = int(D.sum(1).argmin()); med[b] = A[k]; spread[b] = float(np.median(D[k]))
mem = [l.strip() for l in open(P + 'r3t1m_memE.txt') if l.strip()]
RD = sys.argv[1] if len(sys.argv) > 1 else 'r3_r3t1mc24000_memE'   # 結果の置き場(results の下)
print('==', RD)
res = {}
for f in glob.glob(P + 'results/' + RD + '/*.npz'):
    try:
        m = json.loads(str(np.load(f, allow_pickle=True)['meta'])); e = m['episodes'][0]
    except Exception:
        continue
    res[m['task_id']] = bool(e.get('success')) and not e.get('collided')
rows = []
for t in mem:
    if t not in demos or t not in res:
        continue
    b = base_of_name(t); ds = demos[t]
    dev = min(float(np.linalg.norm(d[1] - med[b], axis=-1).mean()) for d in ds)
    multi = len(ds)
    intra = 0.0
    if multi > 1:
        A = np.stack([d[1] for d in ds]); intra = float(np.linalg.norm(A[:, None] - A[None], axis=-1).mean(-1).max())
    rows.append((t, res[t], dev * 100, multi, intra * 100, min(d[2] for d in ds), spread[b] * 100, len(grp[b])))
print(f'基タスク {len(grp)}・手本のある T1 課題 {len(demos)}・memE で対 {len(rows)}・成功 {sum(r[1] for r in rows)}')
print('群の広がり(medoid からの中央、cm)の分布:', np.percentile([v * 100 for v in spread.values()], [10, 50, 90]).round(1))
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 100)]:
    s = [r for r in rows if lo <= r[2] < hi]
    if s:
        print(f'  兄弟の medoid からのずれ {lo}〜{hi}cm: {len(s)} 課題・成功 {sum(r[1] for r in s)}({sum(r[1] for r in s)/len(s):.0%})')
for k in (1, 2, 3):
    s = [r for r in rows if (r[3] == k if k < 3 else r[3] >= 3)]
    if s:
        print(f'  手本の本数 {k}{"+" if k == 3 else ""}: {len(s)} 課題・成功 {sum(r[1] for r in s)}({sum(r[1] for r in s)/len(s):.0%})・本数>1 の手本どうしの差 中央 {np.median([r[4] for r in s]):.1f}cm')
for lo, hi in [(0, 100), (100, 150), (150, 200), (200, 300)]:
    s = [r for r in rows if lo <= r[5] < hi]
    if s:
        print(f'  手本の長さ {lo}〜{hi}: {len(s)} 課題・成功 {sum(r[1] for r in s)}({sum(r[1] for r in s)/len(s):.0%})')
fails = collections.Counter(base_of_name(r[0]) for r in rows if not r[1]); tot = collections.Counter(base_of_name(r[0]) for r in rows)
print('失敗の多い基タスク:')
for b, n in fails.most_common(12):
    print(f'   {n}/{tot[b]}  広がり {spread[b]*100:.1f}cm  {b[:90]}')
# ★ 10/31 ずれ(時間で揃えた)と長さは重なる → 長さで層に分けて、ずれの効き目だけを見る
print('長さ × ずれ(成功/課題):')
for lo, hi in [(0, 150), (150, 200), (200, 300)]:
    cells = []
    for dlo, dhi in [(0, 2), (2, 4), (4, 100)]:
        s = [r for r in rows if lo <= r[5] < hi and dlo <= r[2] < dhi]
        cells.append(f'{dlo}〜{dhi}cm {sum(r[1] for r in s)}/{len(s)}')
    print(f'  長さ {lo}〜{hi}: ' + '・'.join(cells))

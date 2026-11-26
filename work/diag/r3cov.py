import json, glob, sys, collections, re
import numpy as np
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import base_of_name, stem_for, UNSOLV
P = '/home/katsuki-ono/data/parc/'
cat = {r['name']: r['category'] for rows in json.load(open('/work/kit/work/evalcfg/tc.json')).values() for r in rows}
TR = {'T1': ('Background Textures', 'Light Conditions'), 'T2': ('Robot Initial States', 'Sensor Noise', 'Camera Viewpoints', 'Objects Layout')}
ok = collections.defaultdict(set); bad = collections.Counter(); badx = {}
for d in sorted(glob.glob(P + 'r3gen/*')):
    dn = d.rsplit('/', 1)[1]
    if dn in ('_smooth_src', 'evr1gv_i0') or '90' in dn or dn.endswith('sel'):
        continue
    for f in glob.glob(d + '/*.npz'):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z['meta'])); e = m['episodes'][0]
        except Exception as ex:
            bad[dn] += 1; badx.setdefault(dn, f'{type(ex).__name__}: {str(ex)[:80]}'); continue
        if int(m.get('init_off') or 0) != 0 or int(m.get('seed0', 42)) != 42 or int(e.get('seed', 42)) != 42:
            continue
        if e.get('success') and not e.get('collided') and int(e.get('steps') or 999) <= 300:
            ok[m['task_id']].add(dn)
print('読めない', dict(bad)); print(badx)
for tr, cs in TR.items():
    xs = [t for t, c in cat.items() if c in cs]
    poss = [t for t in xs if stem_for(t) not in UNSOLV and not base_of_name(t).endswith('_moved')]
    cov = [t for t in poss if t in ok]
    holes = [t for t in poss if t not in ok]
    kind = collections.Counter('OL_add' if re.search(r'_add_[0-9]+$', t) else 'OL_level' if re.search(r'_level[0-9]+', t) else cat[t][:12] for t in holes)
    print(f'{tr}: 全 {len(xs)}・可能 {len(poss)}・埋まった {len(cov)}({len(cov)/len(poss)*100:.2f}%)・穴 {len(holes)} {dict(kind)}')
    if tr == 'T2':
        open(P + 'r3holes_T2_now.txt', 'w').write(chr(10).join(sorted(holes)) + chr(10))
        bc = collections.Counter(base_of_name(t) for t in holes)
        for b, n in bc.most_common(40):
            print(f'   {n:3d} {b[:100]}')

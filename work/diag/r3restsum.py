import json, collections, sys
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import base_of_name
rs = [json.loads(l) for l in open('/home/katsuki-ono/r3x/rest_T2.jsonl')]
err = [r for r in rs if 'error' in r]
bad = [r for r in rs if r.get('max_mm', 0) > 1.0]; good = [r for r in rs if 'error' not in r and r.get('max_mm', 0) <= 1.0]
print(f'{len(rs)} 課題・エラー {len(err)}・静止で 1mm 超 {len(bad)}・静止で動かない {len(good)}')
cb = collections.Counter(base_of_name(r['task_id']) for r in bad); cg = collections.Counter(base_of_name(r['task_id']) for r in good)
for k in sorted(set(cb) | set(cg), key=lambda k: -(cb[k] + cg[k])):
    print(f'  動く {cb[k]:3d} / 動かない {cg[k]:3d}  {k[:95]}')
print('最初の 1mm が step 0 の割合', sum(r['first_1mm_step'] == 0 for r in bad), '/', len(bad), ' 1〜3mm', sum(1 < r['max_mm'] <= 3 for r in bad))
for r in err[:5]:
    print(r)
open('/home/katsuki-ono/data/parc/r3holes_T2_restok.txt', 'w').write(chr(10).join(sorted(r['task_id'] for r in good)) + chr(10))
open('/home/katsuki-ono/data/parc/r3_rest_unstable_T2.txt', 'w').write(chr(10).join(sorted(r['task_id'] for r in bad)) + chr(10))

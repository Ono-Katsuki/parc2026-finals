# 11/15 軌跡から失敗の型を数える: 最後の 60 step で手先が 5mm 未満しか動かず、並進の指令が 0.2 超 = 押し続けて止まった型
import json, sys, numpy as np, collections
T = collections.defaultdict(list)
for l in open(sys.argv[1]):
    try: d = json.loads(l)
    except Exception: continue
    T[(d['task'], d['ep'])].append(d)
c = collections.Counter(); ex = []
for k, v in T.items():
    if len(v) < 300: c['300 未満(終了)'] += 1; continue
    e = np.array([x['eef'] for x in v[-60:]]); a = np.array([x['act'][:3] for x in v[-60:]])
    mv = float(np.linalg.norm(e.max(0) - e.min(0))); am = float(np.linalg.norm(a, axis=1).mean()); g = float(np.mean([x['act'][-1] for x in v[-60:]]))
    ty = '止まって押し続け' if mv < .005 and am > .2 else ('止まって指令も無い' if mv < .005 else ('動き続け' if mv > .03 else '小さく揺れ'))
    c[ty] += 1; ex.append((ty, k[0][:52], k[1], round(mv, 3), round(am, 2), round(g, 1)))
print(len(T), dict(c))
if len(sys.argv) > 2:
    for x in sorted(ex): print(*x)

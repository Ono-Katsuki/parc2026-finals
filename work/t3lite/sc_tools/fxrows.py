import sys, json, collections
R = collections.defaultdict(lambda: [0, 0, 0, 0, [], 0])
for l in open(sys.argv[1], encoding="utf-8", errors="ignore"):
    if not l.startswith("{"): continue
    r = json.loads(l.split(' | ')[0]); k = (r['task'][2:36].replace('KITCHEN_SCENE', 'KS'), r['ep'] % 2); R[k][0] += 1; R[k][1] += r['success']; R[k][2] += r['done']; R[k][3] += r['collided']; R[k][4].append(r['steps']); R[k][5] += r['steps'] >= 300
for k, v in sorted(R.items()): print(k[0], '揺れ' if k[1] else '素', f'n {v[0]} 成功 {v[1]} done {v[2]} 衝突 {v[3]} 300 {v[5]} step中央 {sorted(v[4])[len(v[4])//2]}')

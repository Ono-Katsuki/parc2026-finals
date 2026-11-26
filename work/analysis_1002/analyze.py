import json, math, collections, statistics as st
R = json.load(open('work/analysis_1002/outcomes_all.json'))
E = collections.defaultdict(dict)     # eval -> (task, seed) -> row
for r in R:
    E[r['eval']][(r['task'], r['seed'])] = r
ok = lambda r: bool(r['succ']) and not r['col']
ref_t2 = set(E['r1sub_t2']); ref_t1 = set(E['r1sub_t1r']); ref_l9 = set(E['r1sub_l90b'])
def kind(name):
    k = set(E[name])
    if k == ref_t2: return 't2'
    if k == ref_t1: return 't1r'
    if len(k & ref_l9) >= 200 and name.endswith('l90b'): return 'l90b'
    return None
# モデル名 → (系統, step)
def parse(name):
    base = name.rsplit('_', 1)[0]
    import re
    m = re.match(r'(r2\w+?)_c(\d+)$', base)
    if m: return m.group(1), int(m.group(2))
    fin = {'r2main': 36000, 'r2no90': 36000, 'r2r1mix': 27000, 'r2fromr1': 18000}
    if base in fin: return base, fin[base]
    m = re.match(r'([a-z0-9]+?)(\d+)$', base)
    if m and m.group(1) in ('f5rep', 'bal', 'balb', 't1bal', 't1balb', 'risonly', 'f5x'): return m.group(1), int(m.group(2))
    return base, None
def summ(name):
    rs = list(E[name].values()); n = len(rs)
    s = sum(ok(r) for r in rs); c = sum(r['col'] for r in rs)
    to = sum((not r['succ']) and (not r['col']) and (r['steps'] or 0) >= 299 for r in rs)
    j = [r['jerk'] for r in rs if ok(r) and r['jerk'] is not None]
    cat = collections.defaultdict(lambda: [0, 0])
    for r in rs: cat[r['cat']][0] += ok(r); cat[r['cat']][1] += 1
    return dict(n=n, s=s, c=c, to=to, jerk=st.median(j) if j else float('nan'), cat={k: v[0] for k, v in cat.items()})
def mcnemar(a, b):
    keys = sorted(set(E[a]) & set(E[b]))
    x = sum(ok(E[a][k]) and not ok(E[b][k]) for k in keys); y = sum(ok(E[b][k]) and not ok(E[a][k]) for k in keys)
    n = x + y
    if n == 0: return x, y, 1.0
    p = sum(math.comb(n, i) for i in range(0, min(x, y) + 1)) / 2 ** n * 2
    return x, y, min(1.0, p)
evals = {k: kind(k) for k in E}
fam = collections.defaultdict(dict)   # (ruler) -> fam -> step -> name
for k, v in evals.items():
    if v: f, s = parse(k)
    if v and s is not None and 'swa' not in k: fam[v].setdefault(f, {})[s] = k
print('=== 0. 機械間の再現(同じ重みを Runpod と box で) ===')
for a, b in [('f5rep27000_t2', 'r1sub_t2'), ('f5rep27000_t1r', 'r1sub_t1r'), ('f5rep0_t2', 'rawbase_t2'), ('f5rep0_t1r', 'rawbase_t1r')]:
    if a in E and b in E:
        x, y, p = mcnemar(a, b); print(f'  {a} vs {b}: 合計 {summ(a)["s"]} vs {summ(b)["s"]}、食い違い {x}+{y}={x+y} 本')
print('\n=== 1. 系統 × step の曲線(t2: 成功/衝突/時間切れ/jerk、カテゴリ) ===')
for ruler in ('t2', 't1r'):
    print(f'-- {ruler}')
    for f in sorted(fam[ruler]):
        row = []
        for s in sorted(fam[ruler][f]):
            m = summ(fam[ruler][f][s]); row.append(f'{s//1000}k:{m["s"]}/c{m["c"]}')
        print(f'  {f:12s} ' + '  '.join(row))
print('\n=== 2. 同じ学習の隣り合う ckpt(18k 以降)の差と入れ替わり ===')
diffs = {'t2': [], 't1r': []}
for ruler in ('t2', 't1r'):
    for f, d in sorted(fam[ruler].items()):
        ss = [s for s in sorted(d) if s >= 18000]
        for a, b in zip(ss, ss[1:]):
            x, y, p = mcnemar(d[a], d[b]); diffs[ruler].append(y - x)
            print(f'  {ruler} {f:10s} {a//1000}k→{b//1000}k: {summ(d[a])["s"]}→{summ(d[b])["s"]} (差 {y-x:+d})、入れ替わり {x+y} 本、p={p:.2f}')
for ruler, ds in diffs.items():
    if len(ds) > 2: print(f'  {ruler}: 隣の ckpt どうしの差の SD = {st.pstdev(ds):.1f}(n={len(ds)}、平均 {st.mean(ds):+.1f})')
print('\n=== 3. 系統の平地(18k〜36k)平均 ===')
for ruler in ('t2', 't1r'):
    for f, d in sorted(fam[ruler].items()):
        ss = [s for s in sorted(d) if 18000 <= s <= 36000]
        if len(ss) < 1: continue
        ms = [summ(d[s]) for s in ss]
        cats = collections.defaultdict(list)
        for m in ms:
            for k, v in m['cat'].items(): cats[k].append(v)
        print(f'  {ruler} {f:10s} ({",".join(str(s//1000) for s in ss)}k) 成功 {st.mean(m["s"] for m in ms):6.1f} 衝突 {st.mean(m["c"] for m in ms):5.1f} 時間切れ {st.mean(m["to"] for m in ms):4.1f} jerk {st.mean(m["jerk"] for m in ms):4.0f} | '
              + ' '.join(f'{k[:6]} {st.mean(v):.1f}' for k, v in sorted(cats.items())))

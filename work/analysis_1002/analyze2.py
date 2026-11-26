import json, math, collections, statistics as st
R = json.load(open('work/analysis_1002/outcomes_all.json'))
E = collections.defaultdict(dict)
for r in R: E[r['eval']][(r['task'], r['seed'])] = r
ok = lambda r: bool(r['succ']) and not r['col']
def mc(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(x, y) + 1)) / 2 ** n)
def paired(a, b, f, cat=None):
    ks = [k for k in set(E[a]) & set(E[b]) if cat is None or E[a][k]['cat'] == cat]
    x = sum(f(E[a][k]) and not f(E[b][k]) for k in ks); y = sum(f(E[b][k]) and not f(E[a][k]) for k in ks)
    return x, y, mc(x, y), len(ks)
col = lambda r: r['col']
print('=== 4. 衝突の対応比較(A だけ衝突 / B だけ衝突、p) ===')
pairs = [('t2', 'f5rep18000', 'r2main_c18000'), ('t2', 'f5rep27000', 'r2main_c27000'), ('t2', 'f5rep36000', 'r2main'),
         ('t2', 'f5rep18000', 'r2no90_c18000'), ('t2', 'f5rep27000', 'r2no90_c27000'), ('t2', 'f5rep36000', 'r2no90'),
         ('t2', 'f5rep18000', 'r2no90nohr_c18000'), ('t2', 'f5rep27000', 'r2r1mix'), ('t2', 'r1sub', 'r2fromr1'), ('t2', 'r1sub', 'r2fromr1_c9000'),
         ('t1r', 'f5rep18000', 'r2main_c18000'), ('t1r', 'f5rep27000', 'r2main_c27000'), ('t1r', 'f5rep36000', 'r2main'),
         ('t1r', 'r1sub', 'r2fromr1'), ('t1r', 'f5rep27000', 'r2r1mix')]
for ru, a, b in pairs:
    A, B = f'{a}_{ru}', f'{b}_{ru}'
    if A in E and B in E:
        x, y, p, n = paired(A, B, col)
        print(f'  {ru:3s} {a:12s} vs {b:18s}: 衝突 {sum(r["col"] for r in E[A].values()):3d} vs {sum(r["col"] for r in E[B].values()):3d}  (A だけ {x:2d} / B だけ {y:2d}, p={p:.3f})')
print('\n=== 5. RIS(t2 の Robot Initial States 40 本)の対応比較 ===')
for a, b in [('f5rep18000', 'r2main_c18000'), ('f5rep27000', 'r2main_c27000'), ('f5rep36000', 'r2main'), ('f5rep27000', 'r2no90_c27000'),
             ('r1sub', 'r2fromr1'), ('f5rep27000', 'r2r1mix')]:
    A, B = f'{a}_t2', f'{b}_t2'
    x, y, p, n = paired(A, B, ok, 'Robot Initial States')
    sa = sum(ok(r) for r in E[A].values() if r['cat'] == 'Robot Initial States'); sb = sum(ok(r) for r in E[B].values() if r['cat'] == 'Robot Initial States')
    print(f'  {a:12s} vs {b:16s}: RIS 成功 {sa} vs {sb}  (A だけ {x} / B だけ {y}, p={p:.3f})')
print('\n=== 6. l90b(LIBERO-90、224 本前後) ===')
for nme in ['rawbase_l90b', 'r1sub_l90b', 'r2no90_c18000_l90b', 'r2no90_l90b', 'r2no90nohr_c18000_l90b', 'r2main_c18000_l90b', 'r2main_l90b',
            'r2fromr1_l90b', 'r2r1mix_c9000_l90b', 'r2r1mix_c18000_l90b']:
    if nme in E:
        rs = list(E[nme].values()); print(f'  {nme:24s} 成功 {sum(ok(r) for r in rs):3d}/{len(rs)}  衝突 {sum(r["col"] for r in rs)}')
print('\n=== 7. 衝突の差がどのタスクで出ているか(t2: R1 系 3 点 vs R2 系 7 点、タスクごとの平均衝突本数 /4) ===')
r1 = ['f5rep18000_t2', 'f5rep27000_t2', 'f5rep36000_t2']
r2 = ['r2main_c18000_t2', 'r2main_c27000_t2', 'r2main_t2', 'r2no90_c18000_t2', 'r2no90_c27000_t2', 'r2no90_t2', 'r2no90nohr_c18000_t2']
tasks = sorted({k[0] for k in E['r1sub_t2']})
rows = []
for t in tasks:
    c1 = st.mean(sum(E[e][k]['col'] for k in E[e] if k[0] == t) for e in r1)
    c2 = st.mean(sum(E[e][k]['col'] for k in E[e] if k[0] == t) for e in r2)
    s1 = st.mean(sum(ok(E[e][k]) for k in E[e] if k[0] == t) for e in r1)
    s2 = st.mean(sum(ok(E[e][k]) for k in E[e] if k[0] == t) for e in r2)
    cat = next(E['r1sub_t2'][k]['cat'] for k in E['r1sub_t2'] if k[0] == t)
    rows.append((c2 - c1, t, cat, c1, c2, s1, s2))
rows.sort(reverse=True)
print('  衝突の差(R2−R1)  R1衝突 R2衝突 | R1成功 R2成功  カテゴリ  タスク')
for d, t, cat, c1, c2, s1, s2 in rows[:10]:
    print(f'  {d:+5.2f}  {c1:4.1f} {c2:4.1f} | {s1:4.1f} {s2:4.1f}  {cat[:8]:8s}  {t[:70]}')
print('  ...')
for d, t, cat, c1, c2, s1, s2 in rows[-5:]:
    print(f'  {d:+5.2f}  {c1:4.1f} {c2:4.1f} | {s1:4.1f} {s2:4.1f}  {cat[:8]:8s}  {t[:70]}')
tot1 = sum(r[3] for r in rows); tot2 = sum(r[4] for r in rows)
always = sum(1 for r in rows if r[3] >= 3.67 and r[4] >= 3.67)
print(f'  合計 衝突 R1 {tot1:.1f} / R2 {tot2:.1f}。両系統とも 4 本中ほぼ全部衝突するタスク {always} 個')
print('\n=== 8. タスクの構造(t2、学習済み 18k 以降の全 18 モデル) ===')
models = [e for e in E if e.endswith('_t2') and set(E[e]) == set(E['r1sub_t2']) and not any(s in e for s in ('0_t2',)) ]
models = [e for e in models if e not in ('f5rep0_t2', 'bal0_t2', 'balb0_t2', 'risonly0_t2', 't1bal0_t2', 't1balb0_t2', 'f5x0_t2', 'rawbase_t2')]
ep = list(E['r1sub_t2'])
always_ok = sum(all(ok(E[m][k]) for m in models) for k in ep); never_ok = sum(not any(ok(E[m][k]) for m in models) for k in ep)
print(f'  モデル {len(models)} 個。160 本のうち 全モデル成功 {always_ok}・全モデル失敗 {never_ok}・揺れる {160 - always_ok - never_ok}')
good = [m for m in models if not any(x in m for x in ('bal', 't1bal', 'risonly'))]
a2 = sum(all(ok(E[m][k]) for m in good) for k in ep); n2 = sum(not any(ok(E[m][k]) for m in good) for k in ep)
print(f'  上位系統だけ({len(good)} 個: f5rep・f5x・r2*・soupa1 など): 全部成功 {a2}・全部失敗 {n2}・揺れる {160 - a2 - n2}')

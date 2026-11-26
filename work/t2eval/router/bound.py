"""★ 11/06 ルーターの上限と交差検証(手元の memG の結果だけ)。
   label は e['success'] かつ衝突なし。家族 = 指示文(同じ指示の課題を同じ折に入れる)で切り、学習した折の「勝ちモデル」が試験の折でも勝つかを見る。
   usage: python bound.py <基準 dir> <他 dir>..."""
import sys, glob, json, re, math, random, collections
import numpy as np
def load(d):
    R = {}
    for f in glob.glob(d + '/*.npz'):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z['meta'])); e = m['episodes'][0]
        R[m['task_id']] = (int(bool(e['success']) and not e['collided']), m.get('instruction') or m.get('task_language') or '', m)
    return R
ds = sys.argv[1:]; A = [load(d) for d in ds]; T = sorted(set.intersection(*[set(a) for a in A]))
Y = np.array([[a[t][0] for a in A] for t in T]); ins = [A[0][t][1] for t in T]
print('課題', len(T), '指示文の種類', len(set(ins)), 'meta', sorted(A[0][T[0]][2].keys())[:25])
print('各モデル', dict(zip([d.split('/')[-1] for d in ds], Y.sum(0).tolist())), '神託(課題ごとに最良)', int(Y.max(1).sum()), '全部成功', int(Y.min(1).sum()))
def scene(t):
    m = re.match(r'[A-Za-z_]*?SCENE\d+', t); return m.group(0) if m else t.split('_')[0]
def verb(i): return ' '.join(i.split()[:2])
cat = [A[0][t][2].get('category') or '' for t in T]
G = {'指示文': ins, 'カテゴリ': cat, '場面': [scene(t) for t in T], '動詞': [verb(i) for i in ins], '場面+動詞': [scene(t) + '|' + verb(i) for t, i in zip(T, ins)]}
rng = random.Random(0)
for nm, g in G.items():
    # 家族は指示文(リーク防止)。特徴 g の値ごとに学習折で最良を選ぶ。無ければ基準(0)
    fam = sorted(set(ins)); res = []
    for rep in range(200):
        rng.shuffle(fam); test = set(fam[:len(fam) // 2]); tr = [i for i, x in enumerate(ins) if x not in test]; te = [i for i, x in enumerate(ins) if x in test]
        tally = collections.defaultdict(lambda: np.zeros(Y.shape[1]))
        for i in tr: tally[g[i]] += Y[i]
        pick = {k: (int(v.argmax()) if v.max() > v[0] else 0) for k, v in tally.items()}
        res.append(sum(Y[i, pick.get(g[i], 0)] - Y[i, 0] for i in te) * 2)
    res = np.array(res); print(f'{nm:8s} 種類 {len(set(g)):3d} 400 本あたりの差 平均 {res.mean():+.1f}(5〜95% {np.percentile(res,5):+.0f}〜{np.percentile(res,95):+.0f})')
# 基準と他が食い違う課題が、指示文の中でどれだけ同じ向きに揃うか
for j in range(1, Y.shape[1]):
    d = Y[:, j] - Y[:, 0]; by = collections.defaultdict(list)
    for i, x in enumerate(ins): by[x].append(int(d[i]))
    mixed = [v for v in by.values() if sum(1 for u in v if u)]
    print(ds[j].split('/')[-1], '得', int((d > 0).sum()), '失', int((d < 0).sum()), '差のある指示文', len(mixed), '上位', sorted(((sum(v), len(v)) for v in mixed), key=lambda a: -abs(a[0]))[:8])
# 同じ指示文が学習にも試験にもある場合(出題を予測できる前提)。課題をランダムに半分に切る
for nm, g in G.items():
    res = []; idx = list(range(len(T)))
    for rep in range(200):
        rng.shuffle(idx); h = len(idx) // 2; tr, te = idx[:h], idx[h:]
        tally = collections.defaultdict(lambda: np.zeros(Y.shape[1]))
        for i in tr: tally[g[i]] += Y[i]
        pick = {k: (int(v.argmax()) if v.max() > v[0] else 0) for k, v in tally.items()}
        res.append(sum(Y[i, pick.get(g[i], 0)] - Y[i, 0] for i in te) * 2)
    res = np.array(res); print(f'課題分割 {nm:8s} 400 本あたりの差 平均 {res.mean():+.1f}(5〜95% {np.percentile(res,5):+.0f}〜{np.percentile(res,95):+.0f})')

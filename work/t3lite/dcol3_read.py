# 11/16 dcol3 の追跡ログから、回ごとに「最初に 1mm を超えた物・その step・そのとき持っていたか」を出す
import re, sys, ast, collections
for f in sys.argv[1:]:
    tr = []; rows = []
    for l in open(f, errors='ignore'):
        if l.startswith('  t') or l.startswith('t'):
            m = re.match(r'\s*t\s*(\d+)', l)
            if m and '動mm' in l:
                try: d = ast.literal_eval(l.split('動mm ')[1].strip().split('}')[0] + '}')
                except Exception: d = {}
                h = re.search(r'持 (\d)', l); g = re.search(r'指 ([\d.]+)/', l)
                tr.append((int(m.group(1)), d, int(h.group(1)) if h else -1, float(g.group(1)) if g else -1))
        elif ' 成功 ' in l and ' 衝突 ' in l and ' ep' in l:
            name = l.split(' ep')[0][:48]; ok = '成功 True' in l; col = '衝突 True' in l
            st = int(re.search(r'step (\d+)', l).group(1))
            first = None; held = False
            for t, d, h, g in tr:
                if h == 1: held = True
                big = {k: v for k, v in d.items() if v > 1.0}
                if big and first is None: first = (t, big, h, held, g)
            rows.append((name, ok, col, st, first, tr[-1][1] if tr else {})); tr = []
    print('==', f, '回', len(rows), '衝突', sum(r[2] for r in rows), '成功', sum(r[1] for r in rows))
    for name, ok, col, st, first, last in rows:
        if col or (first and not ok):
            print(('終了' if st < 300 else '未了'), '衝' if col else '・', name, 'step', st, '初動', first[0] if first else None, '持' if first and first[3] else '前', first[1] if first else '', '| 最後', {k: v for k, v in last.items() if v > 1.0})

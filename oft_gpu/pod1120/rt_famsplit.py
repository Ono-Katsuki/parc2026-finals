#!/usr/bin/env python3
"""★ 11/21 作り直した手本のレグの対を、家族(指示文の頭 = 変種の接尾辞を落とした名前)ごとに読む。
   知りたいこと: 成功を失っているのは「家族の中で手本の差し替えが半端な(速い手本と遅い手本が同じ指示文に混ざる)家族」か。
   家族ごと: 学習の手本の本数と差し替えた割合・評価の課題数(差替 / 元)・A と B の成功・得失。最後に差し替えた割合の帯(0% / 〜50% / 〜99% / 100%)でまとめる。
   usage: rt_famsplit.py <置き場 A> <置き場 B> <rt_assemble.json> <束の orig.json> <手本の表 demo_meta.py の json> [--min 3]   印 RT_FAMSPLIT_DONE
   手本の表 = 学習の手本の全部(名前 → task_id)。rt_assemble.json の rows は束にある本だけなので、束に無い(元のままの)手本はこの表から数える。"""
import collections, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); from rt_losers_lib import L   # 読み込みは rt_losers と同じ

SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$")


def fam(t): return SUF.sub("", t)


A, B = L(sys.argv[1]), L(sys.argv[2]); asm = json.load(open(sys.argv[3])); orig = json.load(open(sys.argv[4]))
mn = int(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 3
tag = {r["name"]: r["tag"] == "採る" for r in asm["rows"]}; dm = json.load(open(sys.argv[5]))
assert not set(tag) - set(dm), "組み立て記録に、手本の表に無い名前がある"
tr = collections.defaultdict(lambda: [0, 0])
for n, v in dm.items(): f = fam(v["task_id"]); tr[f][0] += 1; tr[f][1] += bool(tag.get(n))
print(f"学習の手本 {len(dm)} 本・差し替え {sum(bool(tag.get(n)) for n in dm)} 本")
rep = {t for t, n in orig.items() if tag.get(n)}
ev = collections.defaultdict(list)
for t in sorted(set(A) & set(B)): ev[fam(t)].append(t)
rows = []
for f, ts in ev.items():
    n, k = tr.get(f, [0, 0]); a = sum(A[t][0] for t in ts); b = sum(B[t][0] for t in ts); w = sum(A[t][0] and not B[t][0] for t in ts); l = sum(B[t][0] and not A[t][0] for t in ts)
    lo = sum(B[t][0] and not A[t][0] and t not in rep for t in ts); rows.append((f, n, k / n if n else float("nan"), len(ts), sum(t in rep for t in ts), a, b, w, l, lo))
print(f"評価の家族 {len(rows)}・学習の手本の家族 {len(tr)}(評価に無い家族 {len(set(tr) - set(ev))})")
print("  家族(頭 60 字)                                               手本  差替%  評価(差替)  A  B  得 失(うち元のまま)")
for r in sorted(rows, key=lambda r: (-(r[8] - r[7]), r[0])):
    if r[3] >= mn or r[8] or r[7]: print(f"  {r[0][:60]:60s} {r[1]:4d} {100 * r[2]:5.0f}  {r[3]:3d}({r[4]:3d})  {r[5]:3d} {r[6]:3d}  {r[7]:2d} {r[8]:2d}({r[9]})")
print("== 差し替えた割合の帯(家族ごとの手本の差し替え率)")
for lab, lo, hi in (("0%", -1, 0), ("0 超〜50%", 0, .5), ("50 超〜99%", .5, .9999), ("100%", .9999, 1)):
    S = [r for r in rows if r[1] and lo < r[2] <= hi]
    if S: print(f"  {lab:10s} 家族 {len(S):3d}・評価 {sum(r[3] for r in S):3d} 課題(差替 {sum(r[4] for r in S):3d})  A {sum(r[5] for r in S):3d}・B {sum(r[6] for r in S):3d}  得 {sum(r[7] for r in S):2d}・失 {sum(r[8] for r in S):2d}(元のままの課題の失 {sum(r[9] for r in S)})")
S = [r for r in rows if not r[1]]; print(f"  手本の家族が見つからない評価の家族 {len(S)}・{sum(r[3] for r in S)} 課題: {[r[0][:40] for r in S][:6]}")
print("RT_FAMSPLIT_DONE")

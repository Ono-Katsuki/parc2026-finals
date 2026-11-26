import re, sys, collections
sys.path.insert(0, "oft_gpu/pod1120"); from rt_losers_lib import L
SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$")
fam = lambda t: SUF.sub("", t)
A, B = L(sys.argv[1] + "/memg_r3t2rtc14000_t2"), L(sys.argv[1] + "/memg_r3t2m4c41000_t2")
old = {}
for l in open("records/2026-11-21/t2rt_split/famsplit_t2.txt"):
    m = re.match(r"  (\S+)\s+(\d+)\s+(\d+)\s+(\d+)\(\s*(\d+)\)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\((\d+)\)", l)
    if m: old[m.group(1)] = [int(x) for x in m.groups()[1:]]
ev = collections.defaultdict(list)
for t in sorted(set(A) & set(B)): ev[fam(t)[:60]].append(t)
print("課題", len(set(A) & set(B)), "A", sum(A[t][0] for t in A), "B", sum(B[t][0] for t in B))
rows = []
for f, ts in ev.items():
    o = old.get(f); 
    if not o: continue
    rows.append((o[1], f, len(ts), sum(A[t][0] for t in ts), sum(B[t][0] for t in ts), sum(A[t][0] and not B[t][0] for t in ts), sum(B[t][0] and not A[t][0] for t in ts), o[6], o[7]))
print("帯(差替%)   家族 評価  14k 候補  得 失  差 | 28k の 得 失 差")
for lo, hi in ((0, 0), (1, 20), (21, 40), (41, 60), (61, 75), (76, 85), (86, 100)):
    S = [r for r in rows if lo <= r[0] <= hi]
    print(f"  {lo:3d}〜{hi:3d}%  {len(S):3d} {sum(r[2] for r in S):4d}  {sum(r[3] for r in S):4d} {sum(r[4] for r in S):4d}  {sum(r[5] for r in S):2d} {sum(r[6] for r in S):2d}  {sum(r[5]-r[6] for r in S):+d} | {sum(r[7] for r in S):2d} {sum(r[8] for r in S):2d} {sum(r[7]-r[8] for r in S):+d}")
print("家族ごと(どちらかの版で得失あり)  差替%  評価  14k: 得 失 / 28k: 得 失")
for r in sorted(rows):
    if r[5] or r[6] or r[7] or r[8]: print(f"  {r[0]:3d}% {r[1][:52]:52s} {r[2]:2d}   14k {r[5]} {r[6]} / 28k {r[7]} {r[8]}   {'★両方で負け' if r[6] > r[5] and r[8] > r[7] else ''}")
n14 = {r[1]: r[5] - r[6] for r in rows}; n28 = {r[1]: r[7] - r[8] for r in rows}
import numpy as np
x = np.array([n14[f] for f in n14]); y = np.array([n28[f] for f in n14]); print("家族の差(14k と 28k)の相関", round(float(np.corrcoef(x, y)[0, 1]), 2), "両方で負け", int(((x < 0) & (y < 0)).sum()), "片方だけ負け", int(((x < 0) ^ (y < 0)).sum()))

import collections, json, re, sys
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/oft_gpu/pod1120"); from rt_losers_lib import L
SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$"); fam = lambda t: SUF.sub("", t)
A, B = L(sys.argv[1]), L(sys.argv[2]); asm = json.load(open(sys.argv[3])); orig = json.load(open(sys.argv[4])); dm = json.load(open(sys.argv[5]))
tag = {r["name"]: r["tag"] == "採る" for r in asm["rows"]}; rep = {t for t, n in orig.items() if tag.get(n)}
tr = collections.defaultdict(lambda: [0, 0])
for n, v in dm.items(): f = fam(v["task_id"]); tr[f][0] += 1; tr[f][1] += bool(tag.get(n))
# 評価の課題に、手本が何本あるか(task_id が同じ手本)
per = collections.Counter(v["task_id"] for v in dm.values()); ts = sorted(set(A) & set(B))
print("評価の課題のうち手本が 0 本:", sum(per[t] == 0 for t in ts), "・1 本:", sum(per[t] == 1 for t in ts), "・2 本以上:", sum(per[t] > 1 for t in ts))
def band(f):
    n, k = tr.get(f, [0, 0]); r = k / n if n else -1; return "手本なし" if n == 0 else "0〜10%" if r <= .1 else "10〜50%" if r <= .5 else "50〜80%" if r <= .8 else "80%〜"
T = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
for t in ts:
    k = (band(fam(t)), "差替" if t in rep else "元"); T[k][0] += 1; T[k][1] += A[t][0]; T[k][2] += B[t][0]; T[k][3] += A[t][0] and not B[t][0]; T[k][4] += B[t][0] and not A[t][0]
print("家族の差し替え率の帯 × その課題の手本  n  A(rt28k) B(候補) 得 失")
for k in sorted(T): print(f"  {k[0]:8s} {k[1]:3s} {T[k][0]:4d} {T[k][1]:4d} {T[k][2]:4d}  {T[k][3]:2d} {T[k][4]:2d}")
# 元のままの課題の step の比(両方成功)を帯ごとに
import numpy as np
for b in ("0〜10%", "10〜50%", "50〜80%", "80%〜"):
    for rp in ("元", "差替"):
        r = [A[t][3] / B[t][3] for t in ts if band(fam(t)) == b and (t in rep) == (rp == "差替") and A[t][0] and B[t][0]]
        if r: print(f"  step の比 {b:7s} {rp}: n {len(r):3d} 中央 {np.median(r):.3f}")

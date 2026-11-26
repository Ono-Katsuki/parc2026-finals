"""2 つの版の通しを回ごとに対にして、done どうしの step の差の分布と、大きく延びた/縮んだ回・done なのに衝突へ変わった回を並べる。usage: step_shift.py <名A> <名B> <組...>(work/t3lite/fxh/<名>_<組>_<k>.json か rq_<名>_...)"""
import sys, json, os
def L(n, s, k):
    for f in (f"work/t3lite/fxh/{n}_{s}_{k}.json", f"work/t3lite/fxh/rq_{n}_{s}_{k}.json"):
        if os.path.exists(f):
            R = json.load(open(f)); return R if isinstance(R, list) else R.get("episodes", R.get("results", []))
    return None
a, b = sys.argv[1], sys.argv[2]; D = []; big = []; flip = []
st = lambda r: "ok" if (r["done"] and not r["collided"]) else ("衝d" if r["collided"] and r["done"] else ("衝" if r["collided"] else "--"))
for s in sys.argv[3:]:
    for k in (0, 1):
        A, B = L(a, s, k), L(b, s, k)
        if A is None or B is None or len(A) != len(B): print("無い/本数違い", s, k); continue
        for i, (x, y) in enumerate(zip(A, B)):
            if x["done"] and y["done"]:
                d = int(y["steps"]) - int(x["steps"]); D.append(d)
                if abs(d) >= 15: big.append((s, k, i, str(x.get("task"))[:58], st(x), int(x["steps"]), st(y), int(y["steps"])))
            if st(x) != st(y): flip.append((s, k, i, str(x.get("task"))[:58], st(x), int(x["steps"]), st(y), int(y["steps"])))
import statistics as S
D.sort(); print(f"{a} → {b}: done どうし {len(D)} 本・step の差 中央 {S.median(D):+.0f}・平均 {S.mean(D):+.1f}・±5 以内 {sum(abs(d) <= 5 for d in D)}・+15 以上 {sum(d >= 15 for d in D)}・−15 以下 {sum(d <= -15 for d in D)}")
print("15 以上ずれた回:"); [print("  ", *r) for r in big]
print("結果が変わった回:"); [print("  ", *r) for r in flip]

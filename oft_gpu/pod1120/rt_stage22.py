import collections, json, sys
sys.path.insert(0, "/Users/USER/dev/PARC2026_pre/oft_gpu/pod1120"); from rt_losers_lib import L
A, B = L(sys.argv[1]), L(sys.argv[2]); R = "/Users/USER/dev/PARC2026_pre/work/t2eval/pte/rt/"
dm = json.load(open(R + "t2_demo_meta.json")); asm = json.load(open(sys.argv[3])); tag = {r["name"]: r["tag"] for r in asm["rows"]}
pairs = set(json.load(open(R + "pairs.json"))); tu = set(json.load(open(R + "t2L_takeU.json"))); tz = set(json.load(open(R + "t2L_takeUz.json")))
t2n = {v["task_id"]: n for n, v in dm.items()}
def st(t):
    n = t2n.get(t)
    if n is None: return "0 手本なし"
    if tag.get(n) == "採る": return "5 差し替え"
    if n in tz: return "4 束にあるが Pod で落ちた"
    if n in tu: return "3 回転などの検査で落ちた"
    if n in pairs: return "2 均しで採れず"
    return "1 時間の付け直しで再生失敗"
T = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); ts = sorted(set(A) & set(B))
for t in ts:
    k = st(t); T[k][0] += 1; T[k][1] += A[t][0]; T[k][2] += B[t][0]; T[k][3] += A[t][0] and not B[t][0]; T[k][4] += B[t][0] and not A[t][0]
print("手本の扱い                        n  A(rt28k) B(候補) 得 失")
for k in sorted(T): print(f"  {k:28s} {T[k][0]:4d} {T[k][1]:4d} {T[k][2]:4d}  {T[k][3]:2d} {T[k][4]:2d}")
al = collections.Counter(st(v["task_id"]) for v in dm.values()); print("学習の手本 5,713 本の内訳:", dict(sorted(al.items())))

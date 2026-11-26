import glob, re, collections, numpy as np, os
R = "/root/data/parc/results"; print(os.listdir(R))
SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$")
def load(d):
    o = {}
    for f in glob.glob(f"{R}/{d}/*.npz"):
        z = np.load(f, allow_pickle=True); tid = str(z["tid"]) if "tid" in z.files else os.path.basename(f)[:-13]
        ok = bool(z["success"]) if "success" in z.files else bool(z["ok"]); col = bool(z["collided"]) if "collided" in z.files else False
        o[tid] = (ok and not col, col, int(z["steps"]) if "steps" in z.files else -1)
    return o
z = np.load(glob.glob(f"{R}/memg_r3t2rtc14000_t2/*.npz")[0], allow_pickle=True); print(z.files)
A = load("memg_r3t2rtc14000_t2"); B = load("memg_r3t2m4c41000_t2"); F = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
for t in A:
    if t not in B: continue
    f = SUF.sub("", t)[:62]; c = F[f]; c[0] += 1; c[1] += A[t][0]; c[2] += B[t][0]; c[3] += A[t][0] and not B[t][0]; c[4] += B[t][0] and not A[t][0]; c[5] += (A[t][1] and not A[t][0]) - (B[t][1] and not B[t][0])
print("家族                                                            n  新  今  得  失  衝突の差")
for f, c in sorted(F.items(), key=lambda x: x[1][3] - x[1][4]): 
    if c[3] or c[4]: print(f"{f:62s} {c[0]:3d} {c[1]:3d} {c[2]:3d} {c[3]:3d} {c[4]:3d} {c[5]:+3d}")
la = [t for t in A if t in B and B[t][0] and not A[t][0]]; print("失の本の新しい側: 衝突", sum(A[t][1] for t in la), "時間切れ(300)", sum(A[t][2] >= 300 for t in la), "ほか", sum((not A[t][1]) and A[t][2] < 300 for t in la))
print("時間切れ(300)の数 新", sum(v[2] >= 300 for v in A.values()), "今", sum(v[2] >= 300 for v in B.values()))

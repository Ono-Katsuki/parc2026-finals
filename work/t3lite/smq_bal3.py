"""★ 11/21 同じ課題の成功本の対(長い本・短い本)で、増えた step がどの区間にあるか。区間は指の指令で切る:
   寄せ(最初に閉じる指令まで)・閉じ待ち(閉じる指令から 12 step)・運び(その後、最後に開く指令まで)・離した後。掴み直しがある本は最初の閉じる〜最後の開くを全部「運び」に入れる。
   usage: smq_bal3.py <tj dir> [<tj dir> ...]"""
import numpy as np, json, glob, sys, collections
by = collections.defaultdict(list)
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, act = T[:, :3], T[:, 14:21]
        if not (m["done"] and not m["collided"]): continue
        sp = np.linalg.norm(np.diff(p, axis=0), axis=1); n = len(sp); g = act[:n, 6] > 0; still = sp < 0.003
        if not g.any(): continue
        c0 = int(np.argmax(g)); o1 = n - int(np.argmax(g[::-1]))  # 最初に閉じる step・最後に閉じている step の次
        seg = np.zeros(n, int); seg[c0:min(c0 + 12, n)] = 1; seg[min(c0 + 12, n):o1] = 2; seg[o1:] = 3
        tog = int((np.diff(g.astype(int)) != 0).sum())
        by[m["task"]].append(dict(steps=float(m["steps"]), tog=tog, n=[int((seg == k).sum()) for k in range(4)], st=[int((still & (seg == k)).sum()) for k in range(4)]))
N = ["寄せ", "閉じ待ち", "運び", "離した後"]; P = []
for t, R in by.items():
    R = sorted(R, key=lambda r: r["steps"])
    for i in range(len(R)):
        for k in range(i + 1, len(R)):
            if R[k]["steps"] - R[i]["steps"] >= 10: P.append((R[k], R[i]))
dn = np.array([[a["n"][k] - b["n"][k] for k in range(4)] for a, b in P]); ds = np.array([[a["st"][k] - b["st"][k] for k in range(4)] for a, b in P])
print(f"対 {len(P)}・増えた step の合計 {int(dn.sum())}")
for k in range(4): print(f"  {N[k]:6s} 増えた step {int(dn[:, k].sum()):5d}({100 * dn[:, k].sum() / dn.sum():.0f}%)・うち停滞 {int(ds[:, k].sum()):5d}・長い本で増えた対 {int((dn[:, k] > 0).sum())}/{len(P)}")
A = [r for R in by.values() for r in R]
print(f"全 {len(A)} 本の区間の中央値(step・停滞): " + " / ".join(f"{N[k]} {np.median([r['n'][k] for r in A]):.0f}・{np.median([r['st'][k] for r in A]):.0f}" for k in range(4)) + f" / 指の切替が 3 回以上 {sum(r['tog'] >= 3 for r in A)} 本(step 中央 {np.median([r['steps'] for r in A if r['tog'] >= 3]):.0f}、2 回以下 {np.median([r['steps'] for r in A if r['tog'] < 3]):.0f})")

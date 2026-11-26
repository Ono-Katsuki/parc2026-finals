"""★ 11/21 成功した本の「運び」(最初の閉じる +12 〜 最後の開く)の中で、手が止まっている区間(0.3cm/step 未満が 3 step 以上続く)がいつ・どこにあるかを 1 本ずつ出す。
   usage: smq_bal4.py <tj dir> [<tj dir> ...]   長い順に 16 本"""
import numpy as np, json, glob, sys
rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; p, act = T[:, :3], T[:, 14:21]
        if not (m["done"] and not m["collided"]): continue
        sp = np.linalg.norm(np.diff(p, axis=0), axis=1); n = len(sp); g = act[:n, 6] > 0; still = sp < 0.003
        if not g.any(): continue
        c0 = int(np.argmax(g)); o1 = n - int(np.argmax(g[::-1])); tg = [int(i) + 1 for i in np.where(np.diff(g.astype(int)) != 0)[0]]
        runs = []; i = c0 + 12
        while i < o1:
            if still[i]:
                k = i
                while k < o1 and still[k]: k += 1
                if k - i >= 3: runs.append((i, k - i, round(float(p[i, 2] - p[c0, 2]) * 100, 1), round(float(np.linalg.norm(p[i, :2] - p[o1 - 1, :2])) * 100, 1)))
                i = k
            else: i += 1
        rows.append((m["steps"], d.split("/")[-1][5:-3], m["task"][:44], m["ep"], c0, o1, tg, runs))
for r in sorted(rows, reverse=True)[:16]:
    print(f"{r[0]:4d} {r[1]:5s} {r[2]:44s} ep{r[3]} 閉 {r[4]} 開 {r[5]} 切替 {r[6]}  止まり(開始・長さ・掴んだ高さからの上がり cm・離す所までの水平 cm) {r[7]}")
al = [x for r in rows for x in r[7]]; print(f"全 {len(rows)} 本: 運びの中の止まり {len(al)} 区間・計 {sum(x[1] for x in al)} step。離す所まで水平 3cm 以内 {sum(x[1] for x in al if x[3] <= 3)} step・それより手前 {sum(x[1] for x in al if x[3] > 3)} step")

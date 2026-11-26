"""★ 11/21 物の最初の高さ − 置き場の高さ(obj0 z − tgt0 z)と、成否・step・最後の降下の這い(creep_scan.py と同じ定義)の関係。
   仮説 H2: 持っている間の物の高さの読みは「最初の高さ + 3cm」で下を切る(policy_server の oh[2] = max(oh[2], ZL + .03))。先生が開くのは「物が置き場の高さ + 7.5cm 以下」。
   → obj0 z − tgt0 z > 4.5cm の課題では、開く高さより先に下の切りが効き、頭から物の高さが見えなくなる。usage: zl_gap.py <run 名(fxh の下。_0/_1.json と _tj)>..."""
import json, sys, glob, collections, numpy as np
rows = []
for run in sys.argv[1:]:
    tj = {}
    for f in glob.glob(f"work/t3lite/fxh/{run}_tj/*.npz"):
        z = np.load(f, allow_pickle=True); a = z["traj"][:, 14:21]; p = z["traj"][:, :3]
        m = (a[:, 6] > 0) & (np.abs(a[:, 0]) < .05) & (np.abs(a[:, 1]) < .05) & (a[:, 2] > -.12) & (a[:, 2] < -.005); best = 0; c = 0
        for v in m:
            c = c + 1 if v else 0; best = max(best, c)
        tj[f.split("/")[-1][:-4]] = best
    for s in (0, 1):
        for r in json.load(open(f"work/t3lite/fxh/{run}_{s}.json")):
            if r.get("obj0") is None or r.get("tgt0") is None: continue
            k = f"{r['task']}_ep{r['ep']}"; rows.append((run, r["task"], r["ep"], bool(r["done"] and not r["collided"]), bool(r["collided"]), r["steps"], r["obj0"][2] - r["tgt0"][2], tj.get(k, -1)))
print(f"{len(rows)} 本(置き場のある課題)")
bins = [(-1, .02), (.02, .035), (.035, .045), (.045, .055), (.055, .07), (.07, 1)]
for lo, hi in bins:
    R = [r for r in rows if lo <= r[6] < hi]
    if not R: continue
    ok = [r for r in R if r[3]]; to = [r for r in R if not r[3] and not r[4]]
    print(f"  高さの差 {lo * 100:4.1f}〜{hi * 100:4.1f} cm: {len(R):3d} 本・成功 {len(ok):3d}({100 * len(ok) / len(R):3.0f}%)・時間切れ {len(to):2d}・成功の step 中央 {np.median([r[5] for r in ok]) if ok else 0:5.1f}・這う(12 step 以上) 成功 {sum(r[7] >= 12 for r in ok)} / 失敗 {sum(r[7] >= 12 for r in R if not r[3])}・課題 {len(set(r[1] for r in R))}")
by = collections.defaultdict(list)
for r in rows: by[r[1]].append(r)
print("課題ごと(高さの差の大きい順):")
for t, R in sorted(by.items(), key=lambda kv: -np.mean([r[6] for r in kv[1]])):
    print(f"  {t[:62]:62s} 差 {100 * np.mean([r[6] for r in R]):+5.1f} cm  成功 {sum(r[3] for r in R)}/{len(R)}  step {[r[5] for r in R]}  這う {[r[7] for r in R]}")

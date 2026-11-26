"""摂動なしの落ちた本で「最初の点の高さ」「補正器の読み」「本当の物の高さ」を並べる。usage: zwhy.py <名(例 kzpt_ccl)> [課題名の一部 ...]"""
import json, sys, glob, numpy as np, os
n = sys.argv[1]; keys = sys.argv[2:]
for k in (0, 1):
    R = json.load(open(f"/root/sim/out/{n}_{k}.json")); R = R if isinstance(R, list) else R.get("rows", R.get("episodes", R))
    eps, cur = [], None
    for l in open(f"/root/sim/out/{n}_{k}.xlog"):
        d = json.loads(l)
        if "reset" in d: cur = []; eps.append(cur)
        elif "x" in d and cur is not None: cur.append(d)
    eps = [e for e in eps if e]
    ans = [json.loads(l) for l in open(f"/root/sim/out/{n}_{k}.xlog.ans")]; ans = [a for a in ans if not a["req"]]
    if len(ans) == len(R) + 1: ans = ans[1:]   # 起動時の試し聞き 1 回ぶん
    if len(eps) != len(R) or len(ans) != len(R): print(f"★ 数が合わない shard {k}: 行 {len(R)} xlog {len(eps)} ans {len(ans)}"); continue
    for r, e, a in zip(R, eps, ans):
        if keys and not any(q in r["task"] for q in keys): continue
        tj = f"/root/sim/out/{n}_{k}_tj/{os.path.basename(r['task'])[:120]}_ep{r['ep']}.npz"; z0 = None
        g = glob.glob(f"/root/sim/out/{n}_{k}_tj/*{r['task'][:60]}*_ep{r['ep']}.npz")
        if g: T = np.load(g[0])["traj"]; z0 = T[:, 2]
        x1 = np.array(e[0]["x"]); t1 = e[0]["t"]
        # 掴む前(指が開いている間)の r0z と prior z(手先からの相対)。絶対の高さ = 手先 z + 相対
        pre = [d for d in e if d["g"] < 0][:60]
        def absz(d, i): return (z0[min(d["t"] - 1, len(z0) - 1)] + d["x"][i]) if z0 is not None else float("nan")
        pz = np.median([absz(d, 25) for d in pre[:5]]); rz = [absz(d, 10) for d in pre]
        o = r.get("obj0") or [float("nan")] * 3
        kd = a.get("kdq"); kd = " ".join(f"{v:+.1f}" for v in kd) if kd else "-"
        print(f"{'○' if r['done'] and not r['collided'] else '×'} {r['task'][:46]:46s} ep{r['ep']} step {r['steps']:3d} 物の本当の z {o[2]:.3f} | 最初の点 z {pz:.3f}(物との差 {100 * (pz - o[2]):+5.1f}cm) 掴む点 z 最初 {rz[0]:.3f} 中央 {np.median(rz):.3f}(差 {100 * (np.median(rz) - o[2]):+5.1f}cm) | 種類 {kd}")

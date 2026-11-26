"""★ 11/20 軌跡(eval_t3_policy の PARC_T3_TRAJ)で「jerk と停滞がどの区間に集まっているか」を出す(滑らかさの段の入口)。
usage: smq_where.py <軌跡の置き場> [--all](既定は成功した本だけ)
区間: 出だし(最初の 10 step)/ 指の切り替えの前後(−6〜+12 step)/ 終わり(最後の 10 step)/ それ以外 = 移動。
jerk は pipeline/scorer.py と同じ 3 階差分(dt 0.05)。行動の列 act は方策が返した 7 次元(並進 3・回転 3・指)。"""
import numpy as np, json, glob, sys
D = sys.argv[1]; ALL = "--all" in sys.argv; NM = ["出だし", "指の前後", "終わり", "移動"]
A = {k: [] for k in ("n", "st", "hj", "jj", "stall", "da", "dr")}; per = []
for f in sorted(glob.glob(D + "/*.npz")):
    z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]; n = len(T)
    if (not ALL and not (m["done"] and not m["collided"])) or n < 40: continue
    p, jq, act = T[:, :3], T[:, 7:14], T[:, 14:21]
    hj = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1); jj = np.linalg.norm(np.diff(jq, 3, axis=0) / 0.05 ** 3, axis=1)   # 長さ n-3
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1)[: n - 3]; da = np.r_[0, np.linalg.norm(np.diff(act[:, :3], axis=0), axis=1)][: n - 3]; dr = np.r_[0, np.linalg.norm(np.diff(act[:, 3:6], axis=0), axis=1)][: n - 3]
    g = act[:, 6]; sw = [i for i in range(1, n) if g[i] != g[i - 1]]
    seg = np.full(n - 3, 3); seg[:10] = 0; seg[-10:] = 2
    for s in sw: seg[max(0, s - 6):s + 12] = 1
    row = dict(task=m["task"][:44], ep=m["ep"], n=n, sw=len(sw))
    for k in range(4):
        q = seg == k; row[k] = (q.sum(), hj[q].sum(), jj[q].sum(), (sp[q] < .003).sum(), da[q].sum(), dr[q].sum())
    row["hj"], row["jj"] = hj.mean(), jj.mean(); per.append(row)
if not per: print("本が無い", D); sys.exit(1)
print(f"{D}: {len(per)} 本({'全部' if ALL else '成功だけ'})  step 中央 {np.median([r['n'] for r in per]):.0f}  指の切り替え 中央 {np.median([r['sw'] for r in per]):.0f} 回  手先 jerk 平均の中央 {np.median([r['hj'] for r in per]):.2f}  関節 {np.median([r['jj'] for r in per]):.2f}")
tot = np.array([[r[k] for k in range(4)] for r in per], float)   # 本 × 区間 × 6
S = tot.sum(0); al = S.sum(0)
print("区間      step の割合  手先 jerk の割合(区間内の平均)  関節 jerk の割合(平均)  停滞(<0.3cm/step)の割合(区間内の率)  並進の指令の変化の割合  回転の指令の変化の割合")
for k in range(4):
    s = S[k]; print(f"{NM[k]:6s}   {s[0] / al[0]:6.1%}      {s[1] / al[1]:6.1%}({s[1] / max(s[0], 1):5.2f})            {s[2] / al[2]:6.1%}({s[2] / max(s[0], 1):5.2f})       {s[3] / max(al[3], 1):6.1%}({s[3] / max(s[0], 1):5.1%})                {s[4] / max(al[4], 1e-9):6.1%}          {s[5] / max(al[5], 1e-9):6.1%}")
print(f"全体の停滞の率 {al[3] / al[0]:.1%}")
if "--per" in sys.argv:
    for r in sorted(per, key=lambda r: -r["jj"]): print(f"{r['task']:44s} {r['ep']} n {r['n']:3d} 切替 {r['sw']} 手先 {r['hj']:5.2f} 関節 {r['jj']:5.2f} | " + " ".join(f"{NM[k]} {r[k][2] / max(r[k][0], 1):5.2f}" for k in range(4)))

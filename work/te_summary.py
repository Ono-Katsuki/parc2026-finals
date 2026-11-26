"""10/11 後処理の 80 課題まとめ。設定名 → 4 組の評価ディレクトリ(T1 a/b・T2 a/b)。基準は R1(base)と課題ごとの対。
滑らかさは採点と同じ定義(scorer.py: 手先の位置の avg/rms jerk、dt 0.05、姿勢・位置の経路長)。使い方: te_summary.py [設定名...]"""
import numpy as np, json, glob, sys, math, os
os.chdir(os.path.expanduser("~/dev/PARC2026_pre"))
SETS = {"base": ("base", "bbase", "t2base", "t2bbase"), "bj": ("bj", "bj_b", "bj_t2", "bj_t2b"), "te1": ("te1", "bte1", "t2te1", "t2bte1"), "g8": ("g8", "bg8", "t2g8", "t2bg8")}
def dirs(c): return SETS.get(c, (c, f"{c}_b", f"{c}_t2", f"{c}_t2b"))
def ep_metrics(f):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); ep = m["episodes"][0]; s = z["state_0"]; p = s[:, :3]
    j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1)
    q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    return m["task_id"], dict(ok=bool(ep["success"]) and not bool(ep["collided"]), col=bool(ep["collided"]), steps=ep["steps"],
        aj=float(j.mean()), rj=float(math.sqrt((j ** 2).mean())), opl=float((2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum()),
        cpl=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), sp=ep.get("sparc"), mx=float(j.max()),
        **(lambda jj, jp: dict(jaj=float(jj.mean()), jrj=float(math.sqrt((jj ** 2).mean())), jpl=float(np.linalg.norm(np.diff(jp, axis=0), axis=1).sum())))(np.linalg.norm(np.diff(z["joint_0"], 3, axis=0) / 0.05 ** 3, axis=1), z["joint_0"]) if "joint_0" in z.files else {})
def load(c):
    out = []
    for i, d in enumerate(dirs(c)):
        fs = glob.glob(f"work/eval_te_{d}/*.npz")
        r = dict(ep_metrics(f) for f in fs)
        if fs and not any("jaj" in v for v in r.values()):
            print(f"★ {d}: 関節の記録なし(PARC_REC_JOINT=1 で測り直すと関節 jerk・関節経路が出る)", file=sys.stderr)
        if fs and len(fs) < 20:
            print(f"★ {d}: {len(fs)} 本しかない(途中か失敗)", file=sys.stderr)
        out.append(r)
    return out
B = load(os.environ.get("TE_BASE", "base"))
cfgs = sys.argv[1:] or ["te1", "g8"]
print(f"{'設定':8s} {'課題':>4s} {'T1成功':>6s} {'T2成功':>6s} {'衝突':>4s} {'失/得':>6s} | 両方成功の中央: {'avgJ':>11s} {'rmsJ':>11s} {'姿勢':>11s} {'step':>9s}")
for c in cfgs:
    X = load(c); n = 0; s1 = s2 = sb1 = sb2 = col = colb = L = G = 0; m = {k: ([], []) for k in ("aj", "rj", "mx", "jaj", "jrj", "jpl", "cpl", "opl", "sp", "steps")}
    for i in range(4):
        for k in set(B[i]) & set(X[i]):
            a, b = B[i][k], X[i][k]; n += 1
            if i < 2: s1 += b["ok"]; sb1 += a["ok"]
            else: s2 += b["ok"]; sb2 += a["ok"]
            col += b["col"]; colb += a["col"]; L += a["ok"] and not b["ok"]; G += b["ok"] and not a["ok"]
            if a["ok"] and b["ok"]:
                for kk in m:
                    if kk in a and kk in b: m[kk][0].append(a[kk]); m[kk][1].append(b[kk])
    f = lambda kk: f"{np.median(m[kk][0]):5.2f}→{np.median(m[kk][1]):5.2f}" if m[kk][0] else "-"
    print(f"{c:8s} {n:4d} {sb1:>2d}→{s1:<3d} {sb2:>2d}→{s2:<3d} {colb:>2d}→{col:<2d} {L:>2d}/{G:<2d} | {f('aj'):>11s} {f('rj'):>11s} 最大 {f('mx')} 関節avg {f('jaj')} 関節rms {f('jrj')} 関節経路 {f('jpl')} 位置経路 {f('cpl')} 姿勢 {f('opl')} SPARC {f('sp')} step {f('steps')}")

#!/usr/bin/env python3
"""★ 11/17 jerk 以外の項の現状値(ユーザーの指示)。記録済みの走行(npz)から、成功した本について
   step・手先の経路と「区切り点を直線で結んだ長さ」の比・回転の経路と区切り点間の回転の比・SPARC・関節 jerk(記録がある走行だけ)。
   区切り点 = 始点・グリッパ指令の符号が変わる step・終点。 usage: terms3.py <名前=dir> ..."""
import numpy as np, json, glob, sys, math
def ang(a, b): return 2 * math.acos(min(1.0, abs(float((a * b).sum()))))
def M(f):
    z = np.load(f, allow_pickle=True); e = json.loads(str(z["meta"]))["episodes"][0]
    if not (e["success"] and not e["collided"]): return None
    s = z["state_0"]; a = z["action_0"]; p = s[:, :3]; q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    g = np.sign(a[:, 6]); n = min(len(g), len(p) - 1)
    w = [0] + [i for i in range(1, n) if g[i] != g[i - 1]] + [len(p) - 1]
    w = sorted(set(w))
    pl = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); st = sum(np.linalg.norm(p[w[i + 1]] - p[w[i]]) for i in range(len(w) - 1))
    rl = sum(ang(q[i], q[i + 1]) for i in range(len(q) - 1)); rs = sum(ang(q[w[i]], q[w[i + 1]]) for i in range(len(w) - 1))
    v = np.linalg.norm(np.diff(p, axis=0), axis=1); slow = float((v < 0.002).mean())
    r = dict(steps=e["steps"], path=pl, pratio=pl / max(st, 1e-6), rot=rl, rratio=rl / max(rs, 1e-3), rnet=rs, sparc=e.get("sparc") if e.get("sparc") is not None else float("nan"),
             slow=slow, vmax=float(np.percentile(v, 95)), nseg=len(w) - 1)
    if "joint_0" in z:
        j = z["joint_0"]; jj = np.abs(np.diff(j, 3, axis=0) / 0.05 ** 3); r["jaj"] = float(jj.mean()); r["jrj"] = float(math.sqrt((jj ** 2).mean()))
    return r
for a in sys.argv[1:]:
    n, d = a.split("=", 1); R = [M(f) for f in sorted(glob.glob(d + "/*.npz"))]; S = [r for r in R if r]
    if not S: print(n, "成功 0"); continue
    ks = [k for k in ("steps", "path", "pratio", "rot", "rnet", "rratio", "sparc", "slow", "vmax", "nseg", "jaj", "jrj") if all(k in r for r in S)]
    print(f"{n} 成功 {len(S)}/{len(R)}  " + "  ".join(f"{k} {np.nanmedian([r[k] for r in S]):.3f}" for k in ks))

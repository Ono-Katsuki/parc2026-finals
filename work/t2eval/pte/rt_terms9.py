#!/usr/bin/env python3
"""★ 11/20 均した再生の成功本を、元の本と採点の項(手先 jerk avg・rms・最大、関節 jerk、位置・姿勢の経路、SPARC、step)で対に比べる。
   行動の 3 階差分 a3(自分で決めた代理)で落ちた本が、採点の項では元より良いのか悪いのかを確かめる。
   usage: RT_SET=t1 rt_terms9.py <名前(, 区切り)> [作り手の接頭辞]   途中でも読める"""
import json, math, os, sys
from pathlib import Path

import numpy as np

R = Path("work/t2eval/pte/rt"); SET = os.environ.get("RT_SET", "t2")
ORIG = Path("work/t12demo") / SET / {"t2": "dgte_t2sm2", "t1": "dgte_t1sm4"}[SET]


def terms(z, e):
    n = int(e["steps"]); a = np.asarray(z["action_0"], float)[:n]; s = np.asarray(z["state_0"], float); p = s[:, :3]; q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    j = np.linalg.norm(np.diff(p, n=3, axis=0), axis=1) / 0.05 ** 3
    r = dict(steps=n, a3=float(np.linalg.norm(np.diff(a[:, :6], n=3, axis=0), axis=1).mean()), hj_avg=float(j.mean()), hj_rms=float(np.sqrt((j ** 2).mean())), hj_max=float(j.max()),
             path=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), rot=float(sum(2 * math.acos(min(1.0, abs(float((q[i] * q[i + 1]).sum())))) for i in range(len(q) - 1))),
             sparc=float(e["sparc"]) if e.get("sparc") is not None else np.nan)
    if "joint_0" in z.files:
        jj = np.abs(np.diff(np.asarray(z["joint_0"], float), 3, axis=0) / 0.05 ** 3); r["jj_avg"] = float(jj.mean()); r["jpath"] = float(np.abs(np.diff(np.asarray(z["joint_0"], float), axis=0)).sum())
    return r


def main():
    pre = sys.argv[2] if len(sys.argv) > 2 else ""; X = []
    for n in sys.argv[1].split(","):
        for f in sorted((R / n / "out").glob("*.npz")):
            try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
            except Exception: continue
            if not (e["success"] and not e["collided"]): continue
            on = json.loads(str(np.load(R / n / "src" / Path(m["replay_src"][0]).name, allow_pickle=True)["meta"]))["orig"]
            if not on.startswith(pre): continue
            zo = np.load(ORIG / on, allow_pickle=True); eo = json.loads(str(zo["meta"]))["episodes"][0]; X.append((terms(zo, eo), terms(z, e)))
    for nm, sel in (("成功の全部", lambda o, s: True), ("a3 ≤ 元(今の基準で採る)", lambda o, s: s["a3"] <= o["a3"]), ("a3 > 元(今の基準で落ちる)", lambda o, s: s["a3"] > o["a3"]),
                    ("手先 jerk avg ≤ 元 かつ step ≤ 元", lambda o, s: s["hj_avg"] <= o["hj_avg"] and s["steps"] <= o["steps"])):
        Y = [(o, s) for o, s in X if sel(o, s)]
        if not Y: continue
        print(f"{nm}: {len(Y)} 本")
        for k in ("steps", "a3", "hj_avg", "hj_rms", "hj_max", "jj_avg", "path", "jpath", "rot", "sparc"):
            v = np.array([[o.get(k, np.nan), s.get(k, np.nan)] for o, s in Y], float); v = v[~np.isnan(v).any(1)]
            if not len(v): continue
            better = int((v[:, 1] < v[:, 0]).sum()) if k != "sparc" else int((v[:, 1] > v[:, 0]).sum())
            print(f"    {k:7s} 中央 元 {np.median(v[:, 0]):9.4f} → 新 {np.median(v[:, 1]):9.4f}  比の中央 {np.median(v[:, 1] / v[:, 0]):.3f}  元より良い {better}/{len(v)}")


if __name__ == "__main__":
    main()

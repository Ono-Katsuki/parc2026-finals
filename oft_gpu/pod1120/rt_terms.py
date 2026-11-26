#!/usr/bin/env python3
"""★ 11/20 2 つの評価結果(collect_dpo の npz の置き場)を、両方成功した課題だけで項ごとに比べる(work/t2eval/pte/rt_smooth.py の M と同じ項)。
   項: step・手先の経路の長さ・回転の量・手先の jerk・SPARC・行動の 3 階差分・関節の jerk。成功の対は pair_compare.py で。
   usage: rt_terms.py <置き場 A> <置き場 B> [--names A名,B名]   (比は A / B。1 未満なら A が小さい)"""
import json, math, sys
from pathlib import Path

import numpy as np


def ang(a, b): return 2 * math.acos(min(1.0, abs(float((a * b).sum()))))


def M(f):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
    r = dict(tid=m["task_id"], ok=bool(e["success"]) and not bool(e["collided"]), steps=float(e["steps"]))
    if not r["ok"]: return r
    s = np.asarray(z["state_0"], np.float64); a = np.asarray(z["action_0"], np.float64); p = s[:, :3]; q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    r.update(path=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), rot=float(sum(ang(q[i], q[i + 1]) for i in range(len(q) - 1))),
             sparc=float(e["sparc"]) if e.get("sparc") is not None else float("nan"),
             a3=float(np.linalg.norm(np.diff(a[:, :6], n=3, axis=0), axis=1).mean()) if len(a) >= 4 else float("nan"),
             hj=float(np.linalg.norm(np.diff(p, n=3, axis=0), axis=1).mean() / 0.05 ** 3) if len(p) >= 4 else float("nan"))
    if "joint_0" in z.files and len(z["joint_0"]) >= 4: r["jaj"] = float(np.linalg.norm(np.diff(np.asarray(z["joint_0"], np.float64), 3, axis=0) / 0.05 ** 3, axis=1).mean())
    return r


def main():
    A, B = sys.argv[1:3]; na, nb = (sys.argv[sys.argv.index("--names") + 1].split(",") if "--names" in sys.argv else ("A", "B"))
    ra = {r["tid"]: r for r in (M(f) for f in sorted(Path(A).glob("*.npz")))}; rb = {r["tid"]: r for r in (M(f) for f in sorted(Path(B).glob("*.npz")))}
    both = [t for t in ra if t in rb and ra[t]["ok"] and rb[t]["ok"]]
    print(f"{na} 成功 {sum(r['ok'] for r in ra.values())}/{len(ra)}・{nb} 成功 {sum(r['ok'] for r in rb.values())}/{len(rb)}・両方成功 {len(both)}")
    for key in ("steps", "path", "rot", "hj", "sparc", "a3", "jaj"):
        v = np.array([[ra[t].get(key, float("nan")), rb[t].get(key, float("nan"))] for t in both], float)
        if not len(v): continue
        ok = ~np.isnan(v).any(axis=1); v = v[ok]
        if not len(v): continue
        better = int((v[:, 0] > v[:, 1]).sum()) if key == "sparc" else int((v[:, 0] < v[:, 1]).sum())
        print(f"  {key:6s} {na} {np.median(v[:, 0]):10.4f} / {nb} {np.median(v[:, 1]):10.4f}  比の中央 {np.median(v[:, 0] / v[:, 1]):.3f}  和の比 {v[:, 0].sum() / v[:, 1].sum():.3f}  {na} が良い {better}/{len(v)}")


if __name__ == "__main__":
    main()

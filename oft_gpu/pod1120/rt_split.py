#!/usr/bin/env python3
"""★ 11/21 2 つの評価結果(collect_dpo の npz の置き場)の対を、「手本を差し替えた課題」と「元のままの課題」に分けて読む(差し替えの効きが、差し替えた課題に出ているのか全体に出ているのかを見る)。
   成功の得失(符号検定の両側 p)と、両方成功の本の項(rt_terms.py と同じ: step・経路・回転・手先 jerk・SPARC・行動の 3 階差分・関節 jerk)+ 止まっている step(0.1cm/step 未満)。比は A / B。
   usage: rt_split.py <置き場 A> <置き場 B> <評価の課題の txt> <差し替えた task_id の txt> [--names A名,B名]"""
import json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent)); from rt_terms import M


def still(f):
    z = np.load(f, allow_pickle=True); v = np.linalg.norm(np.diff(np.asarray(z["state_0"], np.float64)[:, :3], axis=0), axis=1); return float((v < .001).sum())


def load(d):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        r = M(f)
        if r["ok"]: r["still"] = still(f)
        out[r["tid"]] = r
    return out


def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def show(nm, ts, ra, rb, na, nb):
    ts = [t for t in ts if t in ra and t in rb]
    w = sum(ra[t]["ok"] and not rb[t]["ok"] for t in ts); l = sum(rb[t]["ok"] and not ra[t]["ok"] for t in ts); both = [t for t in ts if ra[t]["ok"] and rb[t]["ok"]]
    print(f"== {nm}: {len(ts)} 課題  {na} 成功 {sum(ra[t]['ok'] for t in ts)}・{nb} 成功 {sum(rb[t]['ok'] for t in ts)}  得 {w}・失 {l}(符号検定 p={sign_p(w, l):.3f})  両方成功 {len(both)}")
    for key in ("steps", "path", "rot", "hj", "sparc", "a3", "jaj", "still"):
        v = np.array([[ra[t].get(key, float("nan")), rb[t].get(key, float("nan"))] for t in both], float)
        if not len(v): continue
        v = v[~np.isnan(v).any(axis=1)]
        if not len(v): continue
        better = int((v[:, 0] > v[:, 1]).sum()) if key == "sparc" else int((v[:, 0] < v[:, 1]).sum())
        rat = np.median(v[:, 0] / v[:, 1]) if (v[:, 1] != 0).all() else float("nan")
        print(f"  {key:6s} {na} {np.median(v[:, 0]):10.4f} / {nb} {np.median(v[:, 1]):10.4f}  比の中央 {rat:.3f}  和の比 {v[:, 0].sum() / v[:, 1].sum():.3f}  {na} が良い {better}/{len(v)}")


def main():
    A, B, TF, RF = sys.argv[1:5]; na, nb = (sys.argv[sys.argv.index("--names") + 1].split(",") if "--names" in sys.argv else ("A", "B"))
    T = [l.strip() for l in open(TF) if l.strip()]; R = set(l.strip() for l in open(RF) if l.strip()); ra, rb = load(A), load(B)
    show("全部", T, ra, rb, na, nb); show("手本を差し替えた課題", [t for t in T if t in R], ra, rb, na, nb); show("元のままの課題", [t for t in T if t not in R], ra, rb, na, nb)
    print("RT_SPLIT_DONE")


if __name__ == "__main__":
    main()

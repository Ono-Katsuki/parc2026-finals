#!/usr/bin/env python3
"""★ 11/20 均した行動列の 2 通りの再生(例: 開ループ + 余白 と 寄せつき)を、同じ本(task_id)で対にして比べる。
   usage: RT_SET=t1 rt_pair2.py <名前 A(複数は , 区切り)> <名前 B(同)>   途中でも読める(両方に出力がある本だけ)"""
import collections, json, os, re, sys
from pathlib import Path

import numpy as np

R = Path("work/t2eval/pte/rt"); SET = os.environ.get("RT_SET", "t2")
ORIG = Path("work/t12demo") / SET / {"t2": "dgte_t2sm2", "t1": "dgte_t1sm4"}[SET]


def a3(a): a = np.asarray(a, np.float64)[:, :6]; return float(np.linalg.norm(np.diff(a, n=3, axis=0), axis=1).mean()) if len(a) >= 4 else np.nan
def hj(s): p = np.asarray(s, np.float64)[:, :3]; return float(np.linalg.norm(np.diff(p, n=3, axis=0), axis=1).mean() / 0.05 ** 3) if len(p) >= 4 else np.nan


def load(names):
    d = {}
    for n in names.split(","):
        for f in sorted((R / n / "out").glob("*.npz")):
            try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
            except Exception: continue
            src = np.load(R / n / "src" / Path(m["replay_src"][0]).name, allow_pickle=True); sm = json.loads(str(src["meta"])); n_ = int(e["steps"])
            d[m["task_id"]] = dict(ok=bool(e["success"]) and not bool(e["collided"]), col=bool(e["collided"]), steps=n_, a3=a3(z["action_0"][:n_]), hj=hj(z["state_0"]), orig=sm["orig"], nsrc=len(src["action_0"]))
    return d


def fam(t): return re.sub(r"_(table|light|view|tb|add|noise|language|lan|level|sample|cam|robot)[_\d].*$", "", t)


def main():
    A, B = load(sys.argv[1]), load(sys.argv[2]); both = sorted(set(A) & set(B)); c = collections.Counter(); F = collections.defaultdict(lambda: [0, 0, 0])
    O = {}
    for t in both:
        c[(A[t]["ok"], B[t]["ok"])] += 1; f = F[fam(t)]; f[0] += 1; f[1] += A[t]["ok"]; f[2] += B[t]["ok"]
        z = np.load(ORIG / A[t]["orig"], allow_pickle=True); e = json.loads(str(z["meta"]))["episodes"][0]; n_ = int(e["steps"])
        O[t] = dict(steps=n_, a3=a3(z["action_0"][:n_]), hj=hj(z["state_0"]))
    print(f"対 {len(both)} 本: A 成功 {sum(A[t]['ok'] for t in both)} / B 成功 {sum(B[t]['ok'] for t in both)}   両方 {c[(True, True)]}・A だけ {c[(True, False)]}・B だけ {c[(False, True)]}・両方失敗 {c[(False, False)]}")
    for nm, X in (("A", A), ("B", B)):
        ok = [t for t in both if X[t]["ok"]]
        if not ok: continue
        r = {k: np.array([X[t][k] / O[t][k] for t in ok]) for k in ("steps", "a3", "hj")}
        take = sum(1 for t in ok if X[t]["a3"] <= O[t]["a3"] and X[t]["steps"] <= O[t]["steps"])
        print(f"  {nm}: 成功 {len(ok)}・採る(a3 ≤ 元・step ≤ 元) {take}  元との比の中央 step {np.median(r['steps']):.3f} / a3 {np.median(r['a3']):.3f} / hj {np.median(r['hj']):.3f}(hj が元以下 {int((r['hj'] <= 1).sum())}/{len(ok)})"
              f"  失敗のうち衝突 {sum(1 for t in both if X[t]['col'])}・行動列より長く動いた本 {sum(1 for t in both if X[t]['steps'] > X[t]['nsrc'])}")
    print("  家族ごと(本数 A成功 B成功):")
    for k, v in sorted(F.items(), key=lambda x: -x[1][0]): print(f"    {v[0]:4d} {v[1]:4d} {v[2]:4d}  {k[:90]}")


if __name__ == "__main__":
    main()

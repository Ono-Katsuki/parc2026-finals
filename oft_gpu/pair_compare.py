#!/usr/bin/env python3
"""★ 11/02 2 つの評価結果(collect_dpo の npz の置き場)を課題ごとの対で比べる。r3t1m_compare.py の読み方・jerk の定義(採点と同じ式)をそのまま使う。
  タグをまたぐ比べ(T2 の r3t2m3 の ckpt 対 r3t2m 150k = 298 など)用。記録 records/2026-10-30/r3x.md「11/02 最後の箱」。
  成功 = success かつ非衝突。符号検定は割れた対だけ(両側)。jerk は両方成功の対の中央値(手先 avg jerk・関節 avg jerk)。
usage: pair_compare.py <置き場 A> <置き場 B> [課題一覧] [--names A名,B名]
  例: pair_compare.py ~/data/parc/results/r3_r3t2m3c100000_memG ~/data/parc/results/r3_r3t2mc150000_memG ~/data/parc/r3t2m3_memE.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def ep_metrics(z, m, i=0):   # = r3t1m_compare.py
    ep = m["episodes"][i]; s = np.asarray(z[f"state_{i}"], np.float64); p = s[:, :3]
    d = dict(ok=bool(ep.get("success")) and not bool(ep.get("collided")), col=bool(ep.get("collided")), steps=int(ep.get("steps") or len(s)))
    if len(p) >= 4:
        j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1); d["aj"] = float(j.mean())
    if f"joint_{i}" in z.files and len(z[f"joint_{i}"]) >= 4:
        jp = np.asarray(z[f"joint_{i}"], np.float64); jj = np.linalg.norm(np.diff(jp, 3, axis=0) / 0.05 ** 3, axis=1); d["jaj"] = float(jj.mean())
    return d


def load(d, want=None):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        except Exception:
            continue
        if int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42:
            continue
        t = m["task_id"]
        if want is None or t in want:
            out[t] = ep_metrics(z, m, 0)
    return out


args = [a for a in sys.argv[1:] if not a.startswith("--")]
names = next((a.split("=", 1)[1] if "=" in a else None for a in sys.argv[1:] if a.startswith("--names")), None)
A, B = args[0], args[1]
want = {l.strip() for l in open(args[2]) if l.strip()} if len(args) > 2 else None
na, nb = (names.split(",") if names else (Path(A).name, Path(B).name))
a, b = load(A, want), load(B, want)
ts = sorted(set(a) & set(b))
w = sum(a[t]["ok"] and not b[t]["ok"] for t in ts); l = sum(b[t]["ok"] and not a[t]["ok"] for t in ts)
both = [t for t in ts if a[t]["ok"] and b[t]["ok"]]
med = lambda xs: float(np.median(xs)) if xs else float("nan")
print(f"{na}: {sum(a[t]['ok'] for t in ts)}/{len(ts)}(衝突 {sum(a[t]['col'] for t in ts)})  vs  {nb}: {sum(b[t]['ok'] for t in ts)}/{len(ts)}(衝突 {sum(b[t]['col'] for t in ts)})"
      f"  対 {len(ts)}(A {len(a)}・B {len(b)})")
print(f"  得 {w}・失 {l}(符号検定 p={sign_p(w, l):.3f})")
for k, nm in (("aj", "手先 avg jerk"), ("jaj", "関節 avg jerk")):
    xa = [a[t][k] for t in both if k in a[t] and k in b[t]]; xb = [b[t][k] for t in both if k in a[t] and k in b[t]]
    if xa:
        print(f"  両方成功 {len(xa)} の {nm} 中央: {med(xa):.3f} vs {med(xb):.3f}({(med(xa) / med(xb) - 1) * 100:+.1f}%)")

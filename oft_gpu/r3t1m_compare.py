#!/usr/bin/env python3
"""10/30 r3t1m(T1 の全手本を覚えた π)の判定。records/2026-10-30/r3x.md「今夜の続き」の事前の判定。

同じ 400 課題(r3t1m_memE.txt、T1 全体から無作為)・init 0 で、次を課題ごとの対で並べる:
  r3t1m の各 ckpt(memE = seed 42・memG = 初期ノイズ固定・memR = RTC)/ π ベース(memE・memG)/
  提出中の T1 = R1+gvSS(r3gen/evr1gv_i0)/ 手本を作った平均化 OFT(r3gen/dgte_i0)
成功 = success かつ非衝突。符号検定は対が割れたものだけ(両側)。手本のある課題(学習した)と穴(学習していない)にも分ける。
滑らかさは採点と同じ定義(work/te_summary.py の ep_metrics と同じ式): 手先の位置の avg/rms jerk(dt 0.05)・関節の avg/rms jerk(関節の記録があれば)・
位置/姿勢の経路長・step。両方成功の対の中央値で比べる。
usage: r3t1m_compare.py [$P]
"""
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

P = Path(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/data/parc"))
RES = P / "results"
# ★ 11/01 T2 の r3t2m も同じ物差しで(R3CMP_TAG=r3t2m → 課題 r3t2m_memE.txt・結果 r3_r3t2mc*_mem*・π ベース r3_pibase_r3t2m_mem*)
TAG = os.environ.get("R3CMP_TAG", "r3t1m")
TASKS = [l.strip() for l in open(P / f"{TAG}_memE.txt") if l.strip()]


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def ep_metrics(z, m, i=0):
    ep = m["episodes"][i]; s = np.asarray(z[f"state_{i}"], np.float64); p = s[:, :3]
    d = dict(ok=bool(ep.get("success")) and not bool(ep.get("collided")), col=bool(ep.get("collided")), steps=int(ep.get("steps") or len(s)))
    if len(p) >= 4:
        j = np.linalg.norm(np.diff(p, 3, axis=0) / 0.05 ** 3, axis=1)
        q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
        d.update(aj=float(j.mean()), rj=float(math.sqrt((j ** 2).mean())), cpl=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
                 opl=float((2 * np.arccos(np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1))).sum()))
    if f"joint_{i}" in z.files and len(z[f"joint_{i}"]) >= 4:
        jp = np.asarray(z[f"joint_{i}"], np.float64); jj = np.linalg.norm(np.diff(jp, 3, axis=0) / 0.05 ** 3, axis=1)
        d.update(jaj=float(jj.mean()), jrj=float(math.sqrt((jj ** 2).mean())), jpl=float(np.linalg.norm(np.diff(jp, axis=0), axis=1).sum()))
    if ep.get("jerk") is not None:
        d["ajk"] = float(ep["jerk"])   # 行動の jerk(collect_dpo の定義)
    return d


def load(d, want=None):
    out = {}
    for f in glob.glob(str(d / "*.npz")):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        except Exception:
            continue
        if int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) not in (42,):
            continue
        t = m["task_id"]
        if want is not None and t not in want:
            continue
        out[t] = ep_metrics(z, m, 0)
    return out


want = set(TASKS)
demo = set()
for g in ["dgte_i0", "tfill_i0", "dggv_i0"] + sorted(d.name for d in (P / "r3gen").glob("tpl*_i0")):   # ★ 10/30 夜 移植も手本
    for f in glob.glob(str(P / "r3gen" / g / "*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        e = m["episodes"][0]
        if m["task_id"] in want and e.get("success") and not e.get("collided"):
            demo.add(m["task_id"])
ref = {"R1+gvSS": load(P / "r3gen/evr1gv_i0", want), "平均化 OFT": load(P / "r3gen/dgte_i0", want)}
rows = {}
# ★ 10/31 r3t1ms(96k の続きを平滑化した手本で、launch_r3t1ms.sh)も並べ、同じ物差しの 96k と対で比べる
for d in (sorted(RES.glob(f"r3_pibase_{TAG}_mem*")) + sorted(RES.glob(f"r3_{TAG}c*_mem*"), key=lambda x: (int(re.search(r"c(\d+)_", x.name).group(1)), x.name))
          + (sorted(RES.glob("r3_r3t1ms*c*_mem*"), key=lambda x: (re.match(r"r3_(r3t1ms\d*)c", x.name).group(1), int(re.search(r"ms\d*c(\d+)_", x.name).group(1)), x.name))
             if TAG == "r3t1m" else [])):
    if (d / "DONE").exists():
        rows[d.name.replace("r3_", "").replace(f"_{TAG}", "")] = load(d, want)
print(f"== {TAG} の判定({len(TASKS)} 課題・init 0、手本あり {len(demo & want)}・穴 {len(want - demo)})")
KEYS = ("aj", "rj", "jaj", "jrj", "cpl", "opl", "steps", "ajk")


def line(name, X, B, bname):
    ks = [t for t in TASKS if t in X and t in B]
    if not ks:
        return f"   {name:22s} vs {bname}: 対なし"
    w = sum(X[t]["ok"] and not B[t]["ok"] for t in ks); l = sum(B[t]["ok"] and not X[t]["ok"] for t in ks)
    sx = sum(X[t]["ok"] for t in ks); sb = sum(B[t]["ok"] for t in ks)
    hd = [t for t in ks if t in demo]; hh = [t for t in ks if t not in demo]
    both = [t for t in ks if X[t]["ok"] and B[t]["ok"]]
    med = lambda D, k: np.median([D[t][k] for t in both if k in D[t]]) if any(k in D[t] for t in both) else float("nan")
    sm = " ".join(f"{k} {med(X, k):.3g}/{med(B, k):.3g}" for k in KEYS if not math.isnan(med(X, k)))
    return (f"   {name:22s} {sx:3d} vs {bname} {sb:3d}(得 {w}・失 {l}、p={sign_p(w, l):.3g})"
            f" | 手本あり {sum(X[t]['ok'] for t in hd)}/{len(hd)} vs {sum(B[t]['ok'] for t in hd)} ・穴 {sum(X[t]['ok'] for t in hh)}/{len(hh)} vs {sum(B[t]['ok'] for t in hh)}"
            f" | 衝突 {sum(X[t]['col'] for t in ks)} vs {sum(B[t]['col'] for t in ks)}\n      両方成功 {len(both)} の中央(左 / 右): {sm}")


for rn, R in ref.items():
    print(f"-- {rn}: {sum(v['ok'] for v in R.values())}/{len(R)}(手本あり {sum(R[t]['ok'] for t in R if t in demo)}・穴 {sum(R[t]['ok'] for t in R if t not in demo)})")
for name, X in rows.items():
    print(f"-- {name}: {sum(v['ok'] for v in X.values())}/{len(X)}")
    print(line(name, X, ref["R1+gvSS"], "R1+gvSS"))
    base = rows.get("pibase_" + name.split("_")[-1])
    if base is not None and not name.startswith("pibase"):
        print(line(name, X, base, "π ベース同条件"))
    # ★ 11/01 一つ前の ckpt(同じ TAG・同じ物差し)と対で
    mm = re.match(rf"({TAG})c(\d+)_(mem\w)$", name)
    if mm:
        prev = sorted((int(re.match(rf"{TAG}c(\d+)_", k).group(1)), k) for k in rows if re.match(rf"{TAG}c\d+_{mm.group(3)}$", k)
                      and int(re.match(rf"{TAG}c(\d+)_", k).group(1)) < int(mm.group(2)))
        if prev:
            print(line(name, X, rows[prev[-1][1]], f"前の ckpt {prev[-1][0] // 1000}k"))
    m96 = rows.get("r3t1mc96000_" + name.split("_")[-1])
    if name.startswith("r3t1ms") and m96 is not None:
        print(line(name, X, m96, "96k 同条件"))
    # ★ 10/31 r3t1ms2 以降: いまの T1 の候補(R3T1M_CAND、例 r3t1msc14000)と対で。事前の判定はこの行で読む
    cand = os.environ.get("R3T1M_CAND", "")
    C = rows.get(cand + "_" + name.split("_")[-1]) if cand else None
    if C is not None and name.startswith("r3t1ms") and not name.startswith(cand + "_"):
        print(line(name, X, C, f"候補 {cand}"))

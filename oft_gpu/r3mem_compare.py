#!/usr/bin/env python3
"""10/30 r3mem(暗記の密度テスト)の対比較。records/2026-10-30/r3mem.md「判定の差し替え」。

π ベース(results/r3_pibase_r3mem_<物差し>)と r3mem の各 ckpt(results/r3_r3memc<N>_<物差し>)を、同じ課題・init・seed の対で比べる。
  成功 = success かつ非衝突。符号検定は対が割れたものだけ(両側)。
  jerk = 両方成功した対の比(r3mem / ベース)の中央と、減った対の割合の符号検定。
  d50(memE だけ)= 最初の 50 step の行動と学習した手本(r3gen/dgte_t1m200 の action_0)の距離。次元ごとに手本全体の標準偏差で割った差の L2 の平均。
usage: r3mem_compare.py [$P]   (既定 ~/data/parc。ある ckpt を全部並べる)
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


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def load(d):
    out = {}
    for f in glob.glob(str(d / "*.npz")):
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        io, s0 = int(m.get("init_off") or 0), int(m["seed0"])
        for j, e in enumerate(m["episodes"]):
            out[(m["task_id"], io + int(e["seed"]) - s0, int(e["seed"]))] = (e, np.asarray(z[f"action_{j}"], dtype=np.float64))
    return out


demo, acts = {}, []
for f in glob.glob(str(P / "r3gen/dgte_t1m200/*.npz")):
    z = np.load(f, allow_pickle=True)
    m = json.loads(str(z["meta"]))
    a = np.asarray(z["action_0"], dtype=np.float64)
    demo[m["task_id"]] = a; acts.append(a)
sd = np.concatenate(acts).std(0) + 1e-6 if acts else None


def d50(a, b):
    n = min(50, len(a), len(b))
    return float(np.linalg.norm((a[:n] - b[:n]) / sd, axis=1).mean())


def ok(e):
    return bool(e.get("success")) and not e.get("collided")


cks = sorted({int(m.group(1)) for d in RES.glob("r3_r3memc*_mem*") if (m := re.match(r"r3_r3memc(\d+)_mem", d.name))})
print(f"== r3mem の対比較(手本 {len(demo)} 課題)。ckpt {cks}")
for s in ("memE", "memU", "memF", "memS", "memV", "memW", "memN", "memM", "memG"):   # V/W = seed 44/45   # S/N/M = memE の課題を seed 43 / 観測ノイズ σ 0.01 / σ 0.003 で、G = 初期ノイズ固定(10/30 r3x)
    bd = RES / f"r3_pibase_r3mem_{s}"
    if not (bd / "DONE").exists():
        if s in ("memE", "memU", "memF"):
            print(f"  {s}: π ベースが未完")
        continue
    base = load(bd)
    nb = sum(ok(v[0]) for v in base.values())
    print(f"-- {s}: π ベース 成功 {nb}/{len(base)}・衝突 {sum(bool(v[0].get('collided')) for v in base.values())}")
    for n in cks:
        dd = RES / f"r3_r3memc{n}_{s}"
        if not (dd / "DONE").exists():
            continue
        cur = load(dd)
        ks = sorted(set(base) & set(cur))
        w = sum(ok(cur[k][0]) and not ok(base[k][0]) for k in ks); l = sum(ok(base[k][0]) and not ok(cur[k][0]) for k in ks)
        js = [(cur[k][0]["jerk"], base[k][0]["jerk"]) for k in ks if ok(cur[k][0]) and ok(base[k][0]) and cur[k][0].get("jerk") and base[k][0].get("jerk")]
        jr = float(np.median([a / b for a, b in js])) if js else float("nan"); jd = sum(a < b for a, b in js)
        line = (f"   {n:>6} step({n * 8 // 200:>5} 点/課題): 成功 {sum(ok(cur[k][0]) for k in ks)}/{len(ks)}(得 {w}・失 {l}、p={sign_p(w, l):.3g})"
                f"・衝突 {sum(bool(cur[k][0].get('collided')) for k in ks)} | jerk ×{jr:.3f}(減 {jd}/{len(js)}、p={sign_p(jd, len(js) - jd):.3g})"
                f" jerk 中央 {np.median([a for a, _ in js]) if js else float('nan'):.0f}(ベース {np.median([b for _, b in js]) if js else float('nan'):.0f})")
        if s in ("memE", "memS", "memV", "memW", "memN", "memM", "memG") and sd is not None:
            pr = [(d50(cur[k][1], demo[k[0]]), d50(base[k][1], demo[k[0]])) for k in ks if k[0] in demo]
            dw = sum(a < b for a, b in pr); dl = sum(a > b for a, b in pr)
            line += (f" | d50 中央 {np.median([a for a, _ in pr]):.3f}(ベース {np.median([b for _, b in pr]):.3f})"
                     f" 近い {dw}・遠い {dl}(p={sign_p(dw, dl):.3g})")
        print(line)

# ★ 10/30 r3x の後処理(memR = RTC・memA = EMA 0.5・memB = 境界のブレンド 5)は、同じ ckpt の後処理なし(memE)と対で比べる
for s, s0 in (("memR", "memE"), ("memA", "memE"), ("memB", "memE"), ("memG", "memE"), ("memH", "memG")):   # H は G(初期ノイズ固定)と対
    for n in cks:
        dd, de = RES / f"r3_r3memc{n}_{s}", RES / f"r3_r3memc{n}_{s0}"
        if not ((dd / "DONE").exists() and (de / "DONE").exists()):
            continue
        cur, raw = load(dd), load(de)
        ks = sorted(set(cur) & set(raw))
        w = sum(ok(cur[k][0]) and not ok(raw[k][0]) for k in ks); l = sum(ok(raw[k][0]) and not ok(cur[k][0]) for k in ks)
        js = [(cur[k][0]["jerk"], raw[k][0]["jerk"]) for k in ks if ok(cur[k][0]) and ok(raw[k][0]) and cur[k][0].get("jerk") and raw[k][0].get("jerk")]
        jr = float(np.median([a / b for a, b in js])) if js else float("nan"); jd = sum(a < b for a, b in js)
        line = (f"-- {s}({n} step、{s0} と対): 成功 {sum(ok(cur[k][0]) for k in ks)}/{len(ks)}(得 {w}・失 {l}、p={sign_p(w, l):.3g})"
                f"・衝突 {sum(bool(cur[k][0].get('collided')) for k in ks)} | jerk ×{jr:.3f}(減 {jd}/{len(js)}) jerk 中央 {np.median([a for a, _ in js]) if js else float('nan'):.0f}"
                f"({s0} {np.median([b for _, b in js]) if js else float('nan'):.0f})")
        if sd is not None:
            pr = [d50(cur[k][1], demo[k[0]]) for k in ks if k[0] in demo]
            line += f" | d50 中央 {np.median(pr):.3f}"
        print(line)

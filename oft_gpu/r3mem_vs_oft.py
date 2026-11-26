#!/usr/bin/env python3
"""10/30 r3mem を、手本を作った平均化 OFT 自身(r3gen/dgte_i0、同じ init 0・seed 42 で 1 本)と対で比べる。records/2026-10-30/r3mem.md。

T1 で π に暗記させる意味があるかの判断用。採点の T1 は平均化 OFT でも出せるので、π はそれに勝つ必要がある。
  memU(学習していない課題): π(r3mem の ckpt)が平均化 OFT に並ぶか、OFT が失敗した課題を π が解くか、jerk はどちらが小さいか。
  memE(学習した課題): 手本(OFT の成功)と π の jerk の比。
成功 = success かつ非衝突。符号検定は対が割れたものだけ(両側)。
usage: r3mem_vs_oft.py [ckpt 既定 45000]   (box で。S3 の dgte_i0 から memU の課題だけ /work/r3mem_oft に取る)
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

P = Path.home() / "data/parc"
S3 = "s3://S3_BUCKET/data/katsuki-ono/parc/r3gen/dgte_i0/"
CK = sys.argv[1] if len(sys.argv) > 1 else "45000"
OUT = Path("/work/r3mem_oft")


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def ok(e):
    return bool(e.get("success")) and not e.get("collided")


def load(d):  # task_id → 1 本目のエピソード(init 0・seed 42)
    out = {}
    for f in Path(d).glob("*.npz"):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        assert int(m.get("init_off") or 0) == 0 and int(m["seed0"]) == 42, (f.name, m.get("init_off"), m["seed0"])
        out[m["task_id"]] = m["episodes"][0]
    return out


def med(xs):
    return float(np.median(xs)) if xs else float("nan")


# --- memU の課題の OFT の 1 本を S3 から(名前は <task_id>_<8 桁>.npz)---
tids = [l.strip() for l in open(P / "r3mem_memU.txt") if l.strip()]
names = [l.split()[-1] for l in subprocess.run(["aws", "s3", "ls", S3], capture_output=True, text=True, check=True).stdout.splitlines()
         if l.strip().endswith(".npz")]
want = {t: [n for n in names if re.fullmatch(re.escape(t) + r"_[0-9a-f]{8}\.npz", n)] for t in tids}
miss = [t for t, v in want.items() if len(v) != 1]
print(f"memU {len(tids)} 課題: dgte_i0 に 1 本ずつあるのは {len(tids) - len(miss)}(無い/重複 {len(miss)})")
OUT.mkdir(parents=True, exist_ok=True)
inc = [a for t, v in want.items() if len(v) == 1 for a in ("--include", v[0])]
subprocess.run(["aws", "s3", "sync", S3, str(OUT), "--exclude", "*", *inc, "--only-show-errors"], check=True)

for s, ref in (("memU", OUT), ("memE", P / "r3gen/dgte_t1m200")):
    oft = load(ref)
    base = load(P / f"results/r3_pibase_r3mem_{s}")
    cur = load(P / f"results/r3_r3memc{CK}_{s}")
    ks = [t for t in (l.strip() for l in open(P / f"r3mem_{s}.txt")) if t and t in oft and t in base and t in cur]
    print(f"-- {s}({len(ks)} 課題、init 0・seed 42)")
    for nm, d in (("平均化 OFT", oft), ("π ベース", base), (f"r3mem {CK}", cur)):
        print(f"   {nm:<12} 成功 {sum(ok(d[t]) for t in ks)}・衝突 {sum(bool(d[t].get('collided')) for t in ks)}"
              f"・jerk 中央(成功のみ){med([d[t]['jerk'] for t in ks if ok(d[t]) and d[t].get('jerk')]):.0f}")
    w = sum(ok(cur[t]) and not ok(oft[t]) for t in ks); l = sum(ok(oft[t]) and not ok(cur[t]) for t in ks)
    print(f"   r3mem 対 OFT: r3mem だけ成功 {w}・OFT だけ成功 {l}(p={sign_p(w, l):.3g})")
    wb = sum(ok(base[t]) and not ok(oft[t]) for t in ks); lb = sum(ok(oft[t]) and not ok(base[t]) for t in ks)
    print(f"   π ベース 対 OFT: π だけ成功 {wb}・OFT だけ成功 {lb}(p={sign_p(wb, lb):.3g})")
    fl = [t for t in ks if not ok(oft[t])]
    if fl:
        print(f"   OFT が失敗した {len(fl)} 課題: π ベース成功 {sum(ok(base[t]) for t in fl)}・r3mem 成功 {sum(ok(cur[t]) for t in fl)}")
    js = [(cur[t]["jerk"], oft[t]["jerk"]) for t in ks if ok(cur[t]) and ok(oft[t]) and cur[t].get("jerk") and oft[t].get("jerk")]
    if js:
        print(f"   jerk(両方成功 {len(js)} 対): r3mem / OFT の比の中央 ×{med([a / b for a, b in js]):.2f}"
              f"・r3mem が小さい対 {sum(a < b for a, b in js)}")

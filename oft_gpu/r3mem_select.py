#!/usr/bin/env python3
"""10/29 暗記の密度テスト(r3mem)の課題選び。records/2026-10-29/r3_datagen.md「次の提案」。

ユーザーの仮定を、T3 並みの密度で先に確かめる。
平均化 OFT の T1 データ(r3gen/dgte_i0、init 0・seed 42 = 採点と同じ条件で 1 課題 1 本)から、成功(非衝突)の課題を
カテゴリごとに --n 個選び、その npz を r3gen/<--pool> に写す(学習はこれだけ。r3_pi.sh の R3_SOURCES=none R3_GEN_POOLS=<--pool>)。

物差し(r3_pi.sh の memE / memU / memF、$P/<TAG>_mem*.txt):
  memE = 学習した課題(init 0・seed 42 で 1 本 = 学習した手本とまったく同じ条件)
  memU = 学習していない T1 の課題(同じ条件、成否は問わない)= 学習の副作用
  memF = 学習した課題の前半 --nf 個(init 40・41)= 学習した手本と違う初期状態
物差しの課題(work/evalcfg の t1r など)は学習にも memU にも入れない(make_mix の --ruler-init-min が init 0 のファイルを黙って落とすのと、
t1r を「学習していない課題」の物差しとしてそのまま使えるようにするため)。

usage: r3mem_select.py <dgte_i0 dir> <evalcfg dir> <r3gen dir> <$P> --tag r3mem --pool dgte_t1m200 --n 100 --nf 50
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

T1 = ("Background Textures", "Light Conditions")
RULER_FILES = ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("evalcfg"); ap.add_argument("gen"); ap.add_argument("p")
    ap.add_argument("--tag", default="r3mem"); ap.add_argument("--pool", default="dgte_t1m200")
    ap.add_argument("--n", type=int, default=100, help="カテゴリごとの学習課題数(memE・memU も同じ数)")
    ap.add_argument("--nf", type=int, default=50, help="カテゴリごとの memF の課題数(学習課題の先頭から)")
    ap.add_argument("--seed", type=int, default=20261030)
    a = ap.parse_args()
    ev = Path(a.evalcfg)
    ruler = {l.strip() for f in RULER_FILES if (ev / f).exists() for l in open(ev / f) if l.strip()}
    ok, every, path = defaultdict(list), defaultdict(list), {}
    for f in sorted(Path(a.src).glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        c, tid = m["category"], m["task_id"]
        if c not in T1 or tid in ruler:
            continue
        assert int(m.get("init_off") or 0) == 0 and int(m["seed0"]) == 42, (f.name, m.get("init_off"), m["seed0"])
        e = m["episodes"][0]
        every[c].append(tid); path[tid] = f
        if e.get("success") and not e.get("collided") and 20 <= int(e["steps"]) < 300:
            ok[c].append(tid)
    rng = random.Random(a.seed)
    train, unt, fset = [], [], []
    for c in T1:
        xs = sorted(ok[c]); rng.shuffle(xs); pick = xs[:a.n]
        assert len(pick) == a.n, (c, len(pick))
        rest = sorted(set(every[c]) - set(pick)); rng.shuffle(rest)
        train += pick; unt += rest[:a.n]; fset += pick[:a.nf]
        print(f"{c}: 成功 {len(ok[c])} / 全 {len(every[c])}(物差しの課題 {len(ruler)} 件は除外)→ 学習 {len(pick)}・memU {len(rest[:a.n])}・memF {a.nf}")
    out = Path(a.gen) / a.pool
    if out.exists():
        have = sorted(p.name for p in out.glob("*.npz"))
        want = sorted(path[t].name for t in train)
        assert have == want, f"{out} が既にあり中身が違う → 消してからやり直す"
        print(f"{out} は既に同じ中身({len(have)} 本)")
    else:
        out.mkdir(parents=True)
        for t in train:
            shutil.copy2(path[t], out / path[t].name)
        print(f"写した: {len(train)} 本 → {out}")
    P = Path(a.p)
    for nm, xs in (("memE", train), ("memU", unt), ("memF", fset)):
        (P / f"{a.tag}_{nm}.txt").write_text("\n".join(xs) + "\n")
        print(f"物差し {nm}: {len(xs)} 課題 → {P / f'{a.tag}_{nm}.txt'}")
    (out / "SELECT_R3MEM.json").write_text(json.dumps({"seed": a.seed, "n": a.n, "nf": a.nf, "train": train, "memU": unt, "memF": fset,
                                                      "src": str(a.src)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

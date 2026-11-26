#!/usr/bin/env python3
"""10/29 学習した課題の物差し(seen)。records/2026-10-28/r3_design.md の 10/29 の節。

ユーザーの指示→ Track 特化の効き目は「学習に入れた課題」で出るはずなのに、
t1r / t2 は物差しの課題を学習から外していた(ユーザーの指示)。そこで配合(make_mix --leg bal の出力)から課題を選び、
学習に使った初期状態と重ならない init 帯(--init-off から --eps 個)で測る一覧を作る。

collect_dpo の初期状態は seed で変わらず init[init_off + ep](ep = seed - seed0)なので、学習に使った init の番号はファイルの meta から決まる。
seed0 / init_off の無い古いファイル(09/28 より前)は init_off 0・ep = 並びの位置とみなす。人手デモ(seed0 も seed も無い)の課題は init が
対応しないので選ばない。

使い方(r3_pi.sh の評価レーンが seen_<TAG> の物差しを初めて使うときに呼ぶ):
  python r3_seen_ruler.py <配合 dir> <mix_meta json> --cats "Background Textures,Light Conditions" --per "Background Textures=70,Light Conditions=20" \
      --init-off 40 --eps 4 --out ~/data/parc/seen_r3pc.txt
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def used_inits(mix: Path):
    """配合で学習に使ったエピソードの (task_id → init 番号の集合)、init が分からない課題の集合、学習本数。"""
    used, unknown, n_eps = defaultdict(set), set(), Counter()
    for g in json.load(open(mix / "GROUPS.json")):
        for name, idxs in json.load(open(mix / g / "SELECT.json")).items():
            m = json.loads(str(np.load(mix / g / name, allow_pickle=True)["meta"]))
            tid, io, s0 = m["task_id"], m.get("init_off"), m.get("seed0")
            for i in idxs:
                e = m["episodes"][int(i)]
                n_eps[tid] += 1
                if e.get("seed") is None:
                    unknown.add(tid)
                elif s0 is None:
                    used[tid].add(int(io or 0) + int(i))
                else:
                    used[tid].add(int(io or 0) + int(e["seed"]) - int(s0))
    return used, unknown, n_eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mix")
    ap.add_argument("meta", help="make_mix --meta-out(task_id → {suite, category})")
    ap.add_argument("--cats", required=True, help="カンマ区切りのカテゴリ")
    ap.add_argument("--per", default="", help="カテゴリごとの課題数 'Cat=n,Cat=n'(省略時は --n を均等に)")
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--init-off", type=int, default=40, help="測る init の先頭番号(物差しは --eps 個)")
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cats = [c.strip() for c in a.cats.split(",") if c.strip()]
    meta = json.load(open(a.meta))
    if a.per:
        per = {k.strip(): int(v) for k, v in (x.split("=") for x in a.per.split(",") if x.strip())}
    else:   # 配合に実際にあるカテゴリで均等に(Track 特化の配合は --cats の一部しか持たない)
        have = [c for c in cats if any(v.get("category") == c for v in meta.values())]
        per = {c: a.n // max(1, len(have)) for c in have}
    used, unknown, n_eps = used_inits(Path(a.mix))
    band = set(range(a.init_off, a.init_off + a.eps))
    by, why = defaultdict(list), Counter()
    for tid, v in sorted(meta.items()):
        c = v.get("category")
        if c not in per:
            continue
        if tid in unknown:
            why[(c, "init が分からない(人手デモなど)")] += 1
        elif used[tid] & band:
            why[(c, f"学習の init が {min(band)}〜{max(band)} に掛かる")] += 1
        else:
            by[c].append(tid)
    rng = random.Random(a.seed)
    pick = []
    for c in cats:
        xs = by.get(c, [])
        rng.shuffle(xs)
        pick += sorted(xs[:per.get(c, 0)])
        print(f"  {c}: 学習した課題 {len(xs) + sum(n for (cc, _), n in why.items() if cc == c)}・候補 {len(xs)} → {min(len(xs), per.get(c, 0))}",
              file=sys.stderr)
    for (c, w), n in sorted(why.items()):
        print(f"    除いた {c}: {w} {n}", file=sys.stderr)
    if not pick:
        print("★ 選べる課題が無い", file=sys.stderr)
        return 1
    mx = max((max(used[t]) for t in pick if used[t]), default=-1)
    print(f"  seen 物差し {len(pick)} 課題 × init {min(band)}〜{max(band)}(選んだ課題の学習の init は最大 {mx}、"
          f"学習本数の中央値 {int(np.median([n_eps[t] for t in pick]))})→ {a.out}", file=sys.stderr)
    Path(a.out).write_text("\n".join(pick) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

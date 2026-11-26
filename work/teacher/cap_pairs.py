#!/usr/bin/env python
"""★ 10/05 先生の DPO の組を基タスクごとに上限 N 組へ(全 885 組のうちクッキー箱の隣のボウルが 34%、上位 3 基タスクで 55% に偏っていた)。
基タスクの中では変種(task)を順番に回し、各変種の中は向きの差が大きい(cos が小さい)組から取る。
  ./venv/bin/python work/teacher/cap_pairs.py work/dpo_pairs/teacher_pairs_all.json work/dpo_pairs/teacher_pairs.json --cap 80"""
import argparse, json, re
from collections import Counter, defaultdict


def base(t):
    return re.sub(r"_(view|add|light|table|tb|level\d|noise|initstate)\S*$", "", t)


ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--cap", type=int, default=80)
a = ap.parse_args()
P = json.load(open(a.src))
by = defaultdict(lambda: defaultdict(list))
for p in P:
    by[base(p["task"])][p["task"]].append(p)
out = []
for b, variants in by.items():
    queues = [sorted(v, key=lambda p: p["cos"]) for _, v in sorted(variants.items())]
    got = []
    while len(got) < a.cap and any(queues):
        for q in queues:
            if q and len(got) < a.cap:
                got.append(q.pop(0))
    out += got
json.dump(out, open(a.dst, "w"), ensure_ascii=False)
c = Counter(base(p["task"]) for p in out)
print(f"{len(P)} → {len(out)} 組(基タスク {len(c)}、最大 {max(c.values())}、上位 3 の割合 {100*sum(v for _, v in c.most_common(3))/len(out):.1f}%)")
print("引き継ぎ時点別", dict(Counter(p['w'][1].split('__')[0].split('_')[1] if p['w'][1].startswith('full_b') else 'b15' for p in out)),
      "カテゴリ", dict(Counter(p['cat'] for p in out)))

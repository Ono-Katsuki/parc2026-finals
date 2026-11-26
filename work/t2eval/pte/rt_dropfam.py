#!/usr/bin/env python3
"""★ 11/22 T2 の作り直しの束から、指定した家族の本を「差し替えない」側へ戻した orig.json を作る(rt_assemble.py は orig.json に無い本を元のまま置く)。
   家族 = task_id から変種の接尾辞を取ったもの(rt_famsplit.py と同じ)。家族の指定は頭 60 字の前方一致。束のほかのファイル(src・replay.json・tasks.txt)は触らない。
   usage: rt_dropfam.py <束の orig.json> <出力の json> <家族の頭...>   印 RT_DROPFAM_DONE"""
import collections, json, re, sys

SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$")
back = json.load(open(sys.argv[1])); drop = sys.argv[3:]; out = {}; n = collections.Counter(); keep = collections.Counter()
for tid, nm in back.items():
    f = SUF.sub("", tid)
    hit = [d for d in drop if f == d or f.startswith(d)]
    if hit: n[f] += 1
    else: out[tid] = nm; keep[f] += 1
for d in drop:
    if not any(f == d or f.startswith(d) for f in n): sys.exit(f"★ 家族が束に無い {d}")
print(f"束 {len(back)} 本 → 差し替える {len(out)} 本・元へ戻す {sum(n.values())} 本({len(n)} 家族)")
for f, c in sorted(n.items()): print(f"  戻す {c:4d}  {f}")
print(f"残る家族 {len(keep)}")
json.dump(out, open(sys.argv[2], "w")); print("RT_DROPFAM_DONE")

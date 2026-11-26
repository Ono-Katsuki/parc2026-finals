#!/usr/bin/env python3
"""11/19 「終わり」の印を既存の頭の手本から作れるかの下見: 先生の指が 閉じる(10 コマ以上)→ 開く に変わった後のコマが何コマあるか。usage: done_stat.py <手本のフォルダ> [本数]"""
import sys, numpy as np
from pathlib import Path
fs = sorted(Path(sys.argv[1]).glob("*.npz"))[:: max(1, len(list(Path(sys.argv[1]).glob("*.npz"))) // int(sys.argv[2] if len(sys.argv) > 2 else 300))]
post = []; n2 = 0
for p in fs:
    y = np.load(p)["y"]; g = y[:, 6] > 0; ncl = 0; rel = None
    for t, c in enumerate(g):
        if c: ncl += 1
        elif ncl >= 10 and rel is None: rel = t
    post.append(0 if rel is None else len(g) - rel); n2 += ("both" in p.stem or "_and_" in p.stem)
post = np.array(post); print(sys.argv[1], "本", len(fs), "次元", np.load(fs[0])["x"].shape, "離した後あり", (post > 0).sum(), "20 コマ超", (post > 20).sum(), "中央", np.median(post[post > 0]) if (post > 0).any() else 0, "2 つ運ぶ名前", n2)

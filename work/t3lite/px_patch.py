#!/usr/bin/env python3
"""★ 11/23 探針の続き(測定用の写しだけ。提出の形には入れない・動きは変えない): 頭の入力 x そのもの(44 値)を T3_DBG の記録に足す。
   記録から組み直すと、縁でつまむ物は 2 本目の指の位置(左右で違う)が分からず合わない(sc_tools/hx_chk.py: 赤いマグの遅い回で差 0.5〜1.5)。
   usage: px_patch.py <policy_server.py|dir>(pb_patch.py を入れた写しに)"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "px_patch.py" in s: print("もう入っている", p); sys.exit(0)
c = " pb=_pb,"; assert s.count(c) == 1, s.count(c)
s = s.replace(c, c + " x=[round(float(_v), 5) for _v in x],")
s = s.replace("        _pb = None\n", "        _pb = None   # 探針の続き px_patch.py: 入力 x も記録する\n", 1)
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

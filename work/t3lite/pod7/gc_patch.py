#!/usr/bin/env python3
"""★ 11/22 幅の広い物の「指が途中で止まった」は、自分が閉じる指令を出している間だけ読む(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠: 採点は指が半開き(.020)から始まり、開き切り(.0396 前後)へ近づく最後の数 step で「幅 < WIDEW かつ 1 step の変化が小さい」が立ち、
        まだ物の 13〜26cm 上にいるのに「持っている」と読んで閉じていた(t=25〜42)。cm 版の c951・u951・off951・offcl の 200 本のうち 42 本で起き、
        その成功は 13/42(起きなかった本は 84/118)。本・ワイン・バター・フライパンで物の上の空を掴む → 持ち上がらない → 聞き直し、の入り口。
   usage: gc_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; s = open(p).read()
if "gcmd > 0 and w < ww" in s: print("もう入っている", p); sys.exit(0)
a = "hf = (abs(dwp) < 2e-4 and w > .002) if w < .03 else (w < ww and -1.5e-4 < dwp <= 2e-5)"; assert s.count(a) == 1
s = s.replace(a, "hf = (abs(dwp) < 2e-4 and w > .002) if w < .03 else ((self.nz or self.gcmd > 0) and w < ww and -1.5e-4 < dwp <= 2e-5)   # ★ 11/22 開いていく途中の指を「持っている」と読まない(gc_patch.py)")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

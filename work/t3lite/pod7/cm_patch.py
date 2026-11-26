#!/usr/bin/env python3
"""★ 11/22 聞き直しのときの逆投影は、その本の最初の絵で見積もったカメラをそのまま使う(カメラは 1 本の中で動かない。全課題に共通・環境変数は見ない)。
   根拠: 配布の 2 マグ(off951)で 2 つ目のマグの見当が本当の位置から 6〜19cm、どれも同じ向き(x −、y +)にずれていた(1 つ目は 2cm)。
        カメラの網は開始時の絵で学習していて、腕が机の上に伸びた聞き直しの絵では見積もりがずれると見た(fxh/rq_kzs15fddbg_off951_1.dbg.jsonl と公式 init の位置の対)。
   usage: cm_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; s = open(p).read()
if "self.cm0" in s: print("もう入っている", p); sys.exit(0)
a = '        if getattr(self, "camn", None) is not None: CM = self._camm(raw)\n'; assert s.count(a) == 1
b = a + '        if req and getattr(self, "cm0", None) is not None: CM = self.cm0   # ★ 11/22 聞き直しは最初の絵のカメラのまま\n        if not req: self.cm0 = CM\n'
s = s.replace(a, b); open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

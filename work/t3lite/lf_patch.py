#!/usr/bin/env python3
"""★ 11/22 指が開いていて(幅 > .036 = 「一度開き切った」と同じ閾値)、自分の直前の指令が「開く」の間は、補正器の「浮いている」の読み(lf > 0)を捨てる(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠: 開いた指 + 開く指令のままでは物は持てない。それでも補正器が lf > 0 と読むと「持っている」扱いになり、頭は物の上の空で閉じる。
        素の版(kzs15fdcg)の学習外 u951 80 本で、最初の閉じがこの誤読だった回が 5 本(コンロのモカ 2 本 = 物の 11cm 上で閉じて 50 回空を掴む・本・赤いマグ・椀の重ね)、全部失敗。
        学習済み c951 60 本・配布 off951 20 本・引き出し d951 24 本の成功 65 本のうち、この事象のある回は 1 本だけ(2 マグの移動中の 1 step の空閉じ)→ ほかの成功の回は入力が変わらずビット一致。
        モカは、手が止まる高さ(物の上 +7cm)まで降りてから閉じれば掴める(drw_obj_probe.py・物差しの配置で yaw 80 / 46 とも 2/2。成功している C_KITCHEN_SCENE8 のモカも同じ高さで閉じている)。
   lf ≤ 0 の step は触らない(頭に渡す tanh(lf) は変わらない)。gc_patch.py(指だけの持ち判定を閉じる指令の間に限る)の「浮き」の側。
   usage: lf_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "lf_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        if self.FXOPN and not (self.opn or w > .036): lf = 0"; assert s.count(a) == 1, s.count(a)
assert s.count("if float(y[6]) != self.gcmd: self.gcmd, self.gn = float(y[6]), 0") == 2   # 直前の自分の指の指令(reset で −1)
j = s.index("\n", s.index(a))
s = s[:j] + "\n        if lf > 0 and w > .036 and self.gcmd <= 0: lf = 0   # ★ 11/22 開いた指 + 自分の直前の指令が「開く」の間は「浮いている」と読まない(物は持てない。lf_patch.py)" + s[j:]
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

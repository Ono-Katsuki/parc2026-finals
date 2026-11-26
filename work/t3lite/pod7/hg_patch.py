#!/usr/bin/env python3
"""★ 11/20 「開いた指のまま『持っている』と読む」誤読を止める書き換え(頭の入力の計算だけ。段の切り替え・後処理は足さない)。
usage: hg_patch.py <policy_server.py>(その場で書き換える。2 度目は何もしない)
   根拠(records/2026-10-30/r3x.md 11/20 18:00、work/t3lite/pod7/fser.py・preheld2.py):
   「指だけの持ち判定」の広い物の枝は「一度開き切ったあと(w > .036)、指が開き切り手前(w < WIDEW = .0396)で止まっている」を持ちと読む。
   ところが指は開き切り .040 へ 1 step 0.02〜0.04mm でゆっくり近づき続けるので、.0396 を越える直前の 1〜2 step に
   「.0396 未満・1 step の変化 0.02mm 以下」が成り立つことがある(t≈25〜35。学習済み 60 本中 16 本・学習外 80 本中 24〜32 本)。
   その step で頭は「持っている」を見て 3 step 閉じながら上がり、指が閉じて「持っていない」に戻り、開き直してから降り直す(指の切り替え 2 回・6〜10 step の無駄)。
   直し: この枝は「自分の直前の指の指令が閉じる(self.gcmd > 0)」のときだけ読む。閉じる指令のあとに指が途中で止まった = 物を挟んだ、が元の意図。
   観測ノイズを検出した回の枝(ww = .045 if self.gcmd > 0 else 0)は前から同じ条件。全課題共通・固定の規則で、観測から課題を当てない・環境変数も見ない。"""
import sys
p = sys.argv[1]; s = open(p).read()
b = "(self.gcmd > 0 and w < ww and -1.5e-4 < dwp <= 2e-5)"
if b in s: print("もう入っている", p); sys.exit(0)
a = "(w < ww and -1.5e-4 < dwp <= 2e-5)"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, b)
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

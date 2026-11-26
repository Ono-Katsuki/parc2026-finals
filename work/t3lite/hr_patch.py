#!/usr/bin/env python3
"""★ 11/24 閉じ始めの誤読止め: 指が開いたまま(w ≥ 3cm)の「指で持てた」(hf)は、頭が閉じの指令を N step(既定 3)続けて出したあとでなければ立てない(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠(records/2026-10-30/r3x.md 11/24 (31)・sc_tools/hf_edge.py): 提出版 mfwh の off951 + u951 120 本で、指が開いたまま hf が立った瞬間は 33 回。
     立つ直前の閉じの指令が 1〜2 step だけ(閉 → 開 → 閉 のちらつきの直後)の 18 回のうち 17 回は、そのあと 15 step のうちに指が空で閉じ切る(空振り)。その回の成功は 0。
     3 step 以上続いたあとの 12 回は全部、物を挟んで止まっている(成功 10)。
     仕組み: 指令が切り替わった直後は指の動き出しが遅く(1 step 0.1mm)、「閉じの指令のあと指が止まった = 幅の広い物を挟んだ」の条件(−0.15mm < 幅の変化 ≤ 0.02mm)に入る。
     頭は「持った」と読んで、指がまだ 38mm 開いているうちに上がり始め、物の上の空を挟む(モカ → コンロ ep1 は 3 回続けて空振りして 300 step)。
   規則: 直前の step まで持っていなかった(self.hwp が偽)とき、w ≥ 3cm で、閉じの指令の連続が N 未満なら hf を偽にする。持ち続けの掛け金・揺れ止めの前に掛ける(離す側は変えない)。
     人の書いた段の切り替えではない(指の出力は頭のまま。「持っている」の読みの条件を 1 つ足すだけ)。
   usage: hr_patch.py <policy_server.py|dir> [N(既定 3)]   ※ hw_patch.py のあとに掛ける"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read(); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
assert 2 <= N <= 5, N
if "hr_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        lo = 0.0012 if (self.hwp and dwp is not None and dwp > -1.5e-4) else .002"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, f"        if w >= .03 and self.crn < {N} and not self.hwp: hf = False   # ★ 11/24 閉じ始めの誤読止め(hr_patch.py): 指が開いたままの「持てた」は、閉じの指令が {N} step 続いたあとだけ\n" + a)
b = "        if float(y[6]) != self.gcmd: self.gcmd, self.gn = float(y[6]), 0   # 指の指令が切り替わった step(_guard の窓の起点)\n"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + "        self.crn = self.crn + 1 if float(y[6]) > 0 else 0\n")
c = "        self.ncl = 0; self.dsn = 40; self.dfire = False;"; assert s.count(c) == 1, s.count(c)
s = s.replace(c, "        self.crn = 0\n" + c)
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "N =", N)

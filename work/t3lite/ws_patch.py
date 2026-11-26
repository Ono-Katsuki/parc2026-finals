#!/usr/bin/env python3
"""★ 11/22 幅の広い物を「挟んだ」を、指 2 本の幅の和でも読む(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠: 今の判定は指 1 の幅だけを見る(幅 < WIDEW=.0396 かつ 1 step の変化が −0.15〜+0.02mm)。缶が指 1 の側へ数 mm 寄ると、
        挟んでいても指 1 は開き切りの位置(39.7〜40.1mm)のまま、か、缶に押されてゆっくり開く → 「持っていない」扱いのまま閉じた手で 114〜249 step 止まる。
        今夜の形(y4dbg)の off951_0 のスープ缶 2 本(ep3 160 step・失敗 / ep5 114 step・成功だが 139 → 285 step)、kzs15fdbg の摂動なし offcl のスープ缶 5/10 本(全部失敗)。
        指 2 本の和は、寄り方に依らず 開き切り 79.6mm → 挟むと 76.1〜76.2mm(止まった ep5 も、すぐ読めた ep4 も同じ)。
   規則: 自分の直前の指令が閉じる・一度開き切った・指 1 ≥ .03・和 < その回に見た和の最大 − 1mm・和が急に閉じていない(1 step の変化 > −0.3mm)を「土台」とし、
        土台 + 和が止まっている(変化 ≤ +0.04mm)が 6 step 続いたら立てる。立ったあとは土台が続く間は立てたまま。
        6 step 待つので、今の判定がすぐ出る回(成功している回)は今の判定が先に出て入力が変わらない(記録の上で確かめる: $SC/hf_sim2.py)。
        観測ノイズを検出した回(self.nz)は読まない(今までどおり)。11/15 の WM=1(2 本の平均・閾値は固定)/ WM=2(指 2 だけ)とは別の形: 閾値をその回の開き切りから取り、閉じる指令の間だけ読む。
   usage: ws_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "ws_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        if self.WM:   # ★ 11/15 幅の広い物の持ち判定を指 2 本の平均の幅でも見る"; assert s.count(a) == 1, s.count(a)
assert s.count("(self.nz or self.gcmd > 0) and w < ww") == 1   # gc_patch.py の上に入れる
b = "self.wmp = None; self.f2p = None; self.f2m = 0.0;"; assert s.count(b) == 1, s.count(b)
s = s.replace(a, """        if not self.nz:   # ★ 11/22 幅の広い物を挟んだかを指 2 本の幅の和でも読む(ws_patch.py。缶が片側へ寄ると指 1 は開き切りのまま = 今の判定が出ず、閉じた手で 100 step 以上止まっていた)
            sg = w + (-float(o["robot0_gripper_qpos"][1])); self.sgm = max(self.sgm, sg); dsg = None if self.sgp is None else sg - self.sgp; self.sgp = sg
            sb = self.gcmd > 0 and self.opn and w >= .03 and sg < self.sgm - .001 and dsg is not None and dsg > -3e-4
            self.sgn = self.sgn + 1 if (sb and dsg <= 4e-5) else 0; self.sgl = sb and (self.sgl or self.sgn >= 6); hf = hf or self.sgl
""" + a)
s = s.replace(b, b + " self.sgm = 0.0; self.sgp = None; self.sgn = 0; self.sgl = False;")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

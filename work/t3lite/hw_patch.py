#!/usr/bin/env python3
"""★ 11/23 持ちの読み: 直前まで持っていて指がほぼ止まっているなら、指幅の下限を 2mm(掛け金つき 1.5mm)でなく LO(既定 1.2mm)にする(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠(records/2026-10-30/r3x.md 11/23 (9)): 椀の縁をつまんだ指幅は 1.5〜2.6mm に落ち着く。下限 2mm / 1.5mm はその中にあり、
     本当に持って運んでいる椀を「持っていない」と読んで指を開き、落としていた(c951:0 真ん中の椀→棚 ep1 = t=83 w=2.0mm で落として 160→217 step、
     d951:0 C_KITCHEN_SCENE1 ep2 = w=1.9mm で 6.3cm から落として失敗、揃えた基準の c951:0 E_KITCHEN_SCENE5 棚の椀 ep0 = w=1.5mm で 13.8cm から落として失敗)。
     空で閉じ切るときの指幅は 1 step ごとに 1.98 → 1.55 → 1.31 → 1.17 → 1.10 …(0.50 で止まる)と 0.2mm/step より速く通り過ぎるので、
     「1 step の縮みが 0.15mm 未満」を条件にすれば、空の閉じを読む step は今と 1 step も変わらない(work/t3lite/sc_tools/empty_close.py)。
   規則: 直前の step で持っていて(held)、この step の指幅の縮みが 0.15mm 未満なら、下限 lo を LO にする。掛け金(HLAT)の下限もこれより上げない。
     直前に持っていない回(開いていく途中・閉じていく途中)は 1 ビットも変わらない。
   usage: hw_patch.py <policy_server.py|dir> [LO(m・既定 .0012)]"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
LO = float(sys.argv[2]) if len(sys.argv) > 2 else .0012
if "hw_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        lo = .002\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, f"        lo = {LO!r} if (self.hwp and dwp is not None and dwp > -1.5e-4) else .002   # ★ 11/23 持ちの読み(hw_patch.py): 直前まで持っていて指がほぼ止まっているなら、縁つまみの薄い持ち(1.5〜2mm)も持っていると読む\n")
a = "            if self.hl and dwp is not None: lo = self.HLAT; hf = hf or dwp < 2e-4\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "            if self.hl and dwp is not None: lo = min(lo, self.HLAT); hf = hf or dwp < 2e-4\n")
a = "        held = (lf > 0 or hf) and w > lo\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "        held = (lf > 0 or hf) and w > lo; self.hwp = bool(held)\n")
b = "        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None\n"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + "        self.hwp = False\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "LO =", LO)

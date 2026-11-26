#!/usr/bin/env python3
"""★ 11/20 並進の指令の「立ち上がり」に 1 step あたりの変化の上限 SLEW を掛ける書き換え(滑らかさの段の 1 つ目の変種)。
usage: sl_patch.py <policy_server.py> [SLEW 既定 0.15](その場で書き換える。2 度目は何もしない)
   根拠(work/t3lite/smq_where.py と成功 1 本の追跡、records/2026-10-30/r3x.md 11/20 17:00): 手先・関節の jerk の山は「動きの切り替わり」
   (頭の出力が 0 → ±1 に変わる step)と t=0 にある。指数平均 0.3 は切り替わった最初の 1 step で 0.30 進み、そこが山になる(手先 14・関節 33〜48。間は 2・1〜6)。
   大きさが増える向きだけ 1 step ±SLEW に抑え、減る向き(止まる・寄せの減速)は今までどおり通す = 止まる距離は伸びない。t=0 も 0 から立ち上がる。
   全部の課題に同じ固定の係数で掛かる決定論的な後処理で、観測も環境変数も見ない。"""
import sys
p = sys.argv[1]; sl = sys.argv[2] if len(sys.argv) > 2 else "0.15"; s = open(p).read()
if "self.SLEW" in s: print("もう入っている", p); sys.exit(0)
a = "; y[:3] = self.pa"; assert s.count(a) == 2, s.count(a); s = s.replace(a, "; y[:3] = self._slew(self.pa)")   # 掴んで置く型と什器の型の 2 か所
a = "self.opn, self.off, self.pa, self.bow = False, None, None, np.zeros(2, np.float32);"; assert s.count(a) == 1, s.count(a); s = s.replace(a, a + " self.po = np.zeros(3);")
a = "    AEMA = 0.3\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + f"    SLEW = {float(sl)}   # ★ 11/20 並進の指令の立ち上がりの上限(1 step あたり。固定の係数・環境変数は見ない。work/t3lite/pod7/sl_patch.py)\n"
              "    def _slew(self, a):   # 大きさが増える向きだけ 1 step ±SLEW に抑える(減る向きはそのまま通す)。全課題共通の決定論的な後処理\n"
              "        if not self.SLEW: return a\n"
              "        lim = np.clip(a, self.po - self.SLEW, self.po + self.SLEW); self.po = np.where(np.abs(a) <= np.abs(self.po), a, lim); return self.po.copy()\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "SLEW", float(sl))

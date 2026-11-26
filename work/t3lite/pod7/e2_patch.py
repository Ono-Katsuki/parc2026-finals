#!/usr/bin/env python3
"""★ 11/22 並進の指数平均 0.3 の 1 段を、固定係数 0.46 の 2 段に替える書き換え(滑らかさの段の変種。Codex の案 4・机上は smq_filt.py で指令の 2 階差分 1.00 → 0.79、平均の遅れは 2.33 → 2.35 step でほぼ同じ)。
usage: e2_patch.py <policy_server.py> [係数 既定 0.46](sl_patch.py の後に当てる。2 度目は何もしない)
全部の課題・全部の step に同じ固定の係数で掛かる決定論的な後処理。観測も環境変数も見ない。/reset で状態を消す。"""
import sys
p = sys.argv[1]; k = sys.argv[2] if len(sys.argv) > 2 else "0.46"; s = open(p).read()
if "self.pb" in s: print("もう入っている", p); sys.exit(0)
a = "self.pa = y[:3].copy() if self.pa is None else self.AEMA * y[:3] + (1 - self.AEMA) * self.pa; y[:3] = self._slew(self.pa)"
assert s.count(a) == 2, s.count(a); s = s.replace(a, "y[:3] = self._slew(self._ema2(y[:3]))")
a = "self.po = np.zeros(3);"; assert s.count(a) == 1, s.count(a); s = s.replace(a, a + " self.pb = None;")
a = "    AEMA = 0.3\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, f"    AEMA = {float(k)}\n"
              "    def _ema2(self, v):   # ★ 11/22 固定係数の指数平均を 2 段(全課題共通。work/t3lite/pod7/e2_patch.py)\n"
              "        self.pa = v.copy() if self.pa is None else self.AEMA * v + (1 - self.AEMA) * self.pa\n"
              "        self.pb = self.pa.copy() if self.pb is None else self.AEMA * self.pa + (1 - self.AEMA) * self.pb; return self.pb.copy()\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "2 段", float(k))

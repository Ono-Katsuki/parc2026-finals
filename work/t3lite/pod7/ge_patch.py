#!/usr/bin/env python3
"""★ 11/22 指の指令のばたつき止め: 頭の指の出力(符号を取る前)に固定係数の指数平均を掛けてから符号を取る書き換え。
根拠: 配布 4 課題の全部重ね(fxh/rq_kzs15fdrk_off951_tj)で、失敗した本に 1 step ごとの開閉の往復が並ぶ(red mug ep7 は運んだ先で 128〜145 step に 10 回)。
usage: ge_patch.py <policy_server.py> [係数 既定 0.4](2 度目は何もしない)
全部の課題・全部の step に同じ固定の係数で掛かる決定論的な後処理。観測も環境変数も見ない。/reset で状態を消す。"""
import sys
p = sys.argv[1]; k = sys.argv[2] if len(sys.argv) > 2 else "0.4"; s = open(p).read()
if "self.gfe" in s: print("もう入っている", p); sys.exit(0)
a = "y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)"
assert s.count(a) == 2, s.count(a); s = s.replace(a, "y[6] = self._gh(float(y[6])); y = np.clip(y, -1, 1).astype(np.float64)")
a = "self.po = np.zeros(3);"; assert s.count(a) == 1, s.count(a); s = s.replace(a, a + " self.gfe = None;")
a = "    AEMA = "; assert s.count(a) == 1, s.count(a)
s = s.replace(a, f"    GEMA = {float(k)}\n"
              "    def _gh(self, v):   # ★ 11/22 指の出力に固定係数の指数平均 → 符号(全課題共通。work/t3lite/pod7/ge_patch.py)\n"
              "        v = max(-1.0, min(1.0, v)); self.gfe = v if self.gfe is None else self.GEMA * v + (1 - self.GEMA) * self.gfe; return 1.0 if self.gfe > 0 else -1.0\n" + a)
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "指の指数平均", float(k))

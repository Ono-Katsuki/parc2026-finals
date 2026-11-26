#!/usr/bin/env python3
"""★ 11/23 離す境目の這い止め: 置き場の真上まで降りてきたら、持っている間の物の高さの下限を ZL + 3cm から ZL + F(既定 2.5cm)へ下げる(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠(records/2026-10-30/r3x.md 11/23 (17)〜(20)): 頭の入力は、持っている間の物の高さを ZL + 3cm 以上に留めている(掴んだ直後から「上がった」と読ませるため)。
     段差(掴んだ高さ ZL − 置き場の見当)が 3〜4.5cm の課題(皿の上へ置く)では、下限 = 置き場 + 6.2〜7.1cm が、手本の離す境目(物 ≤ 置き場 + 7.5cm)のすぐ下に来る。
     頭の境目はこの入力の辺りで 6〜6.7cm と低く、物が下限まで降りても頭には「まだ下限の高さ」としか見えず、降下の指令(物 = 置き場 + 6cm で 0 になる)がほぼ 0 のまま
     40〜60 step 這う(今夜の形 204 本中 7 本・全部「赤いマグを皿へ」。1 本は 300 step の時間切れ)。
     探針 px の記録した頭の入力に、この置き換えを当てて頭に聞くと(sc_tools/hx_probe.py・開ループ)、這う 4 本が 19〜44 step 早く開き、時間切れの 1 本も開く。ほかの 15 本は開く step が 1 つも動かない。
   規則: 持っていて(「持っている」が 3 step 続き、物の見当が一度 ZL + 3cm より上がったあと)、物が置き場の真上(水平 4cm 以内)で 置き場の見当 + H まで降りてきて、
     段差(ZL − 置き場の見当)が D 以下なら、そこから離すまで下限を ZL + F にする。F > 2cm なので「上がった」の読み(物 − ZL > 2cm)は保つ(着地の第 1 案の失敗 = 頭が掴みの段へ戻る、を避ける)。
     物の本当の読みが ZL + 3cm より上の step は 1 ビットも変わらない。段差が D を超える課題(棚・引き出しから降ろす)は着地 zp_patch.py(M = D)の受け持ちで、ここでは変えない。
     人の書いた「離す」規則ではない(指の出力は頭のまま。入力の下限の値を変えるだけ)。
   usage: fp_patch.py <policy_server.py|dir> [F(m・既定 .025)] [H(m・既定 .14)] [D(m・既定 .10)]   ※ zp_patch.py のあとに掛ける(前でも後でもよいが、mk_t3kz.sh は z/m → f の順)"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
F = float(sys.argv[2]) if len(sys.argv) > 2 else .025; H = float(sys.argv[3]) if len(sys.argv) > 3 else .14; D = float(sys.argv[4]) if len(sys.argv) > 4 else .10
assert .02 < F < .03, F
if "fp_patch.py" in s: print("もう入っている", p); sys.exit(0)
a1 = "        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"; a2 = "        oh[2] = max(oh[2], _zl + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"
assert s.count(a1) + s.count(a2) == 1, (s.count(a1), s.count(a2)); a = a1 if s.count(a1) else a2
s = s.replace(a, f"""        _fz = float(e[2] + r1[2]); self.fhn = self.fhn + 1 if held else 0; self.fpl = bool(held) and (self.fpl or (self.fhn >= 3 and oh[2] > self.ZL + .03))   # ★ 11/23 離す境目の這い止め(fp_patch.py): 置き場の真上で 置き場 + {H!r}m まで降りたら、離すまで物の高さの下限を ZL + {F!r}m に
        self.fps = self.fpl and (self.fps or (self.ZL - _fz <= {D!r} and oh[2] <= _fz + {H!r} and float(np.hypot(*(oh[:2] - e[:2] - r1[:2]))) < .04))
""" + a.replace(" + .03) if held", f" + ({F!r} if self.fps else .03)) if held"))
b = "        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None\n"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + "        self.fpl = False; self.fps = False; self.fhn = 0\n")
c = "lf=float(lf), hf=bool(hf),"
if s.count(c) == 1: s = s.replace(c, c + " fps=bool(self.fps),")   # 測定用の写し(T3_DBG の記録がある版)だけ
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "F =", F, "H =", H, "D =", D)

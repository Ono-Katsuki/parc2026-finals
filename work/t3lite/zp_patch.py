#!/usr/bin/env python3
"""★ 11/23 着地: 置き場の真上で降ろすあいだ、頭に渡す「掴んだ高さ(ZL)」を置き場の高さからも決める(頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠(records/2026-10-30/r3x.md 11/23 02:10 (e)): 頭の入力は、持っている間の物の高さを ZL+3cm 以上に留めている(掴んだ直後から「上がった」と読ませるため。mini4.py see と同じ)。
     置き場が掴んだ所より低い課題(棚・引き出し・コンロ・電子レンジ → 卓・皿)では、降ろす間じゅう物が「ZL+3cm にある」ことになり、
     手本の規則(物の高さ ≤ 置き場 + 7.5cm で離す)がいつまでも成り立たず、全速(1.35cm/step)で当たるまで降りて押しつける。
     押しつけた着地は、置き場の皿・椀を 1.3〜25mm 押す。同じ高さどうしの課題は 3〜6cm 上でゆっくり離し、皿を 1mm 超動かした回が無い。
   規則: 持っていて(物の見当が一度 ZL+3cm より上がったあと)、物が置き場の真上(水平 4cm 以内)で 置き場の見当 + H まで降りてきたら、
     そこから離すまで、ZL の代わりに min(ZL, 置き場の見当の高さ + K) を使う(下限と「ZL − 手の高さ」の入力の両方)。
     → 頭には「同じ高さどうしの課題で、物を置き場の上 H まで降ろしてきた」ときと同じ入力になる。
     ZL ≤ 置き場 + K の回(同じ高さどうし・低い所から高い所へ)は 1 ビットも変わらない。運びの間・掴む前・離した後も変わらない。
     第 1 案(下限だけ変える)は不採用: 「上がった」の読み(物 − ZL > 2cm)が外れ、頭が掴みの段に戻って宙で止まった(c951:0 棚の椀 ep0・170 → 195 step)。
     ★ 11/23 03:55 掛け金は「持っている」が N step 続いてから(既定 3): 指が開いたまま運ぶ途中に「持っている」が 1 step だけ誤って立つ回があり(off951:1 2 マグ ep4 t=128・幅 .0393)、
       その 1 step に掛け金が両方立って頭の入力が 1 step だけ変わり、100 step 先の際どい掴み(幅 .004)が滑って 288 → 300 になった(基準 nt との対で 失 1)。
       ★ 11/23 04:50 訂正: 「短い連なりはこの 1 本だけ」は誤り。3 step 未満で掛け金が立つ連なりは他の組にもある(records/2026-10-30/r3x.md 11/23 (11)(a))。
     ★ 11/23 04:50 zp 系(zq・zr・zg)は見送り: 基準 nt との対で 公式の成功 67 → 65(104 本)。押しつけが置きの見当の外れを偶然助けていた回が落ちる。提出の形には入れない。
     ★ 11/23 06:10 見送りを取り消し(ユーザーの指示): 同じ 104 本で厳しい成功(動かす物のほかは 1mm 超動かさない)は 53 → 58。
       隠し課題の関心物の付け方は分からないので、採否は厳しい成功も並べて読む。N=3(zr)を重ねた写し zwh(zp + ws + hw。縁の寄せ rc は厳しい成功で害と分かり外した)で全組を測る。
     ★ 11/23 07:10 段差の下限 M(掴んだ高さ ZL − 置き場の見当 > M のときだけ掛け金 zps を立てる): 5 組 124 本を段差の帯で分けると(sc_tools/zp_flip.py・基準 nt → zq)、
       効いたのは段差 15.9cm 以上(棚・引き出しから降ろす)だけ: 厳しい成功 30 → 35・step 差の合計 −1(9cm 超の 58 本)。
       段差 4.5〜9cm(16 本。背の高い缶・瓶を同じ高さへ置く = 段差は物の半分の高さ)は成否が 1 本も変わらず step だけ +59(配布のスープ缶 +3〜+13)。
       段差 3.5〜4.5cm は K 3.5cm のすぐ上で入力が 1〜4mm 変わり、際どい掴み直しの回が 1 本落ちた(c951:1 中央の椀 → 皿 ep1)。
       → M=.10 で、段差 10cm 以下の回は基準と 1 ビットも変わらない。M=0(既定)は今までと同じ。
   usage: zp_patch.py <policy_server.py> [H(m・既定 .14)] [K(m・既定 .035)] [N(step・既定 3。0 で zq と同じ)] [M(m・既定 0)]"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
H = float(sys.argv[2]) if len(sys.argv) > 2 else .14; K = float(sys.argv[3]) if len(sys.argv) > 3 else .035; N = int(sys.argv[4]) if len(sys.argv) > 4 else 3; M = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
if "zp_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, f"""        _tz = float(e[2] + r1[2]); self.zhn = self.zhn + 1 if held else 0; self.zpl = bool(held) and (self.zpl or (self.zhn >= {N} and oh[2] > self.ZL + .03))   # ★ 11/23 着地(zp_patch.py): 置き場の真上で 置き場 + {H!r}m まで降りたら、離すまで ZL を置き場の高さからも決める
        self.zps = self.zpl and (self.zps or ({("self.ZL - _tz > " + repr(M) + " and ") if M > 0 else ""}oh[2] <= _tz + {H!r} and float(np.hypot(*(oh[:2] - e[:2] - r1[:2]))) < .04))
        _zl = min(self.ZL, _tz + {K!r}) if self.zps else self.ZL
        oh[2] = max(oh[2], _zl + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e
""")
a = "                            [self.ZL - e[2], np.tanh(lf),"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "                            [_zl - e[2], np.tanh(lf),")
b = "        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None\n"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + "        self.zpl = False; self.zps = False; self.zhn = 0\n")
c = "lf=float(lf), hf=bool(hf),"
if s.count(c) == 1: s = s.replace(c, c + " zpl=bool(self.zpl), zps=bool(self.zps),")   # 測定用の写し(T3_DBG の記録がある版)だけ
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "H =", H, "K =", K, "N =", N, "M =", M)

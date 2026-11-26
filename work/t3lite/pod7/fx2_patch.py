#!/usr/bin/env python3
"""★ 11/21 什器の「触れる点・向かう先」だけを 4 本目の Qwen(model_weights/qwen_fx2)に答えさせる書き換え。
usage: fx2_patch.py <policy_server.py>(その場で書き換える。2 度目は何もしない)
   根拠(records/2026-10-30/r3x.md 11/21 11:15・11:40): 什器だけの課題は、見た目・視点・ノイズを全部重ねると 18/24 → 1/24。型の頭は 22/22 で合っていて、
   外しているのは 3 本目(qwen_fx = ft17k)の点だけ(A の水平の誤差 中央 0.3cm → 15.9cm)。点だけ教え直した読み手に替えると 1 → 5/24(得 4 失 0)。
   型の頭 fxh は 3 本目の隠れ状態で学習したので qwen_fx はそのまま残し、点の答え(gen)だけ 4 本目に替える。
   切り替えは重みのフォルダがあるかどうかだけ(環境変数は見ない)。什器でないと読んだ課題では 4 本目は呼ばれない = 掴んで置く側の動きは変わらない。
   全部の課題に同じ学習済みの読み手が同じ手順で掛かる(課題名や観測での分岐は足していない)。"""
import sys
p = sys.argv[1]; s = open(p).read()
if "self.qwenf2" in s: print("もう入っている", p); sys.exit(0)
a = '        self.qwenf = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx"), dtype=qdt).to(dev).eval() if (D / "qwen_fx").is_dir() else None'; assert s.count(a) == 1, s.count(a)
s = s.replace(a, '        self.qwenf2 = AutoModelForImageTextToText.from_pretrained(str(D / "qwen_fx2"), dtype=qdt).to(dev).eval() if (D / "qwen_fx2").is_dir() else None   # ★ 11/21 什器の点だけを答える 4 本目(全部重ねの画で教え直した版。型は 3 本目のまま)\n' + a)
a = "            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf)\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "            if self.fxa is not None: ansf = gen(txt, 60, self.qwenf2 if self.qwenf2 is not None else self.qwenf)\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "qwenf2 の行", s.count("qwenf2"))

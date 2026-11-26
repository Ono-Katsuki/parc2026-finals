#!/usr/bin/env python3
"""★ 11/23 着地(背の高い物): zp_patch.py の上に重ねる。置き場の真上で降ろすあいだ、頭に渡す「持っている物の高さ」を、掴む点でなく物の原点の高さで渡す
   (頭の入力の計算だけ。全課題に共通・環境変数は見ない)。
   根拠(records/2026-10-30/r3x.md 11/23 (10)): 背の高い物(瓶・本)は、種類の網が出す「掴む高さのずれ」g(6〜9cm)を物の見当に足して掴む(手は原点の 7〜8cm 上)。
     持っている間も物の高さは「原点 + g」のまま頭に渡るので、原点が置き場の 3〜4cm 上で止まっても、頭には置き場の 10〜11cm 上に見え、
     手本の規則(物の高さ ≤ 置き場 + 7.5cm で離す)がいつまでも成り立たず、閉じたまま当たるまで降りて、行き先の椀を 2.6〜25mm 押していた。
     マグは g ≈ 0 で、持っている間「物 = 手の 8〜12cm 下」が頭に渡り、置き場の上で離している(行き先を 1mm 超動かした回が無い)。
   規則: g > 2cm の物を持っていて、物の原点(= 見当 − g)が置き場の真上(水平 4cm 以内)で 置き場 + H まで降りてきたら(zp_patch の掛け金を原点の高さで掛ける)、
     そこから離すまで、物の高さを g だけ下げて渡す。g ≤ 2cm の回(204 本中 176 本)は 1 ビットも変わらない。運びの間・掴む前・離した後も変わらない。
   usage: zg_patch.py <policy_server.py>(zp_patch.py を入れた後に)"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "zg_patch.py" in s: print("もう入っている", p); sys.exit(0)
assert "zp_patch.py" in s, "先に zp_patch.py"
a = "        self.zps = self.zpl and (self.zps or (oh[2] <= _tz + "; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "        _g = float(self.gofs[2]) if (float(self.gofs[2]) > .02 and not self.fixp) else 0.0   # ★ 11/23 着地(zg_patch.py): 背の高い物は、置き場の真上では原点の高さで渡す\n        self.zps = self.zpl and (self.zps or (oh[2] - _g <= _tz + ")
a = "        oh[2] = max(oh[2], _zl + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "        oh[2] = max(oh[2] - (_g if self.zps else 0.0), _zl + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

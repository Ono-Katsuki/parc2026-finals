#!/usr/bin/env python3
"""★ 11/20 高さの止め(zc_patch.py)を「上へは ±ZC のまま・下へは ZD まで補正器の読みを通す」片側だけの止めにする書き換え。
usage: za_patch.py <policy_server.py> [ZD m 既定 0.07](zc_patch.py の後に。その場で書き換える。2 度目は何もしない)
   根拠(Pod の摂動なし cs60・kzpt_ccl と /root/sim/zwhy.py): 候補 kzp は摂動なしで サラダドレッシング ep0 ×2 を掴めなくなった(基準は成功)。
   最初の点の高さが物の中心 +12.8cm(成功する ep1 は +6.7cm)= 最初の点が 6cm 高く、基準では補正器の読みが下へ直していたのを ±5mm の止めが塞いでいた。
   全重ねで補正器が外すのは上向き(+2〜+5cm、物の上の空を掴み続ける)なので、上へは今までどおり塞ぎ、下へは通す。固定の係数・環境変数は見ない。"""
import sys
p = sys.argv[1]; zd = sys.argv[2] if len(sys.argv) > 2 else "0.07"; s = open(p).read()
if "self.ZD" in s: print("もう入っている", p); sys.exit(0)
a = "float(np.clip(oh[2] - prior[2], -self.ZC, self.ZC))"; assert s.count(a) == 1, s.count(a); s = s.replace(a, "float(np.clip(oh[2] - prior[2], -self.ZD, self.ZC))")
a = "    ZC = "; assert s.count(a) == 1, s.count(a); i = s.index(a); j = s.index("\n", i) + 1
s = s[:j] + f"    ZD = {float(zd)}   # ★ 11/20 下へは補正器の読みを ZD[m] まで通す(片側だけの止め。固定の係数・環境変数は見ない。work/t3lite/pod7/za_patch.py)\n" + s[j:]
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "ZD", float(zd))

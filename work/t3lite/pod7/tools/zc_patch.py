#!/usr/bin/env python3
"""★ 11/20 掴む前の「物の高さ」を、最初の点(Qwen の答え)の高さの ±ZC に収める書き換え。usage: zc_patch.py <policy_server.py> [ZC m 既定 0.005](その場で書き換える。2 度目は何もしない)
   根拠(work/t3lite/pod7/alose_why.py・Pod の全重ね 種 951): 最初の点の高さは |ずれ| 1.5cm 超が cs60 0/54・u40h 8/54 なのに、
   補正器(手首の絵)の高さの読みは cs60 18/54・u40h 28/54 で 1.5cm 超。どの版でも落ちる「持ち上がらず」の本は読みが +2〜+5cm 高く、物の上の空を 14〜39 回掴んでいた。
   水平は今までどおり補正器の読み(最初の点の ±10cm)。持っている間は今までどおり(掴む直前の「物 − 手」)。全部の課題に同じ固定の係数で掛かる入力の計算で、環境変数は見ない。"""
import sys
p = sys.argv[1]; zc = sys.argv[2] if len(sys.argv) > 2 else "0.005"; s = open(p).read()
if "self.ZC" in s: print("もう入っている", p); sys.exit(0)
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep('        if not held: self.off = oh - e\n',
    '        if not held: oh[2] = prior[2] + float(np.clip(oh[2] - prior[2], -self.ZC, self.ZC)); self.off = oh - e   # ★ 11/20 掴む前の高さは最初の点の高さの ±ZC(補正器の高さの読みは全重ねで +2〜+5cm 高く外し、物の上の空を掴み続けていた。work/t3lite/zc_patch.py)\n')
a = '    HOLDC = '; i = s.index(a); assert s.count(a) == 1; j = s.index("\n", i) + 1
s = s[:j] + f'    ZC = {float(zc)}   # ★ 11/20 掴む前の物の高さを最初の点の高さの ±ZC[m] に収める(固定の係数・環境変数は見ない)\n' + s[j:]
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "ZC", float(zc))

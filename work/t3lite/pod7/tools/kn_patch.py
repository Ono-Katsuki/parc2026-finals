#!/usr/bin/env python3
"""★ 11/20 測定専用(提出に入れない): 種類の網の答え kd を、Qwen が答えた物の名前から決めた値に差し替える = 「種類の値が全部正しかったら」の上限。
   11/20 の対の読みで、全重ねでは種類の網の値が 60 本中 23 本で変わる一方、Qwen の答えた名前から作ったラベルは 280/280 で正解と一致した。
   名前で分岐するのは提出に使えない。ここで上限を測り、効くなら Qwen の隠れ状態から kd を出す学習した頭に置き換える。
   usage: kn_patch.py <policy_server.py>(その場で書き換え。環境変数 T3_KNAME があるときだけ差し替える)"""
import sys
p = sys.argv[1]; s = open(p).read()
if "T3_KNAME" in s: print("もう入っている", p); sys.exit(0)
a = "            if kd is not None:\n                rim_ = bool(kd[4] > 0)"
assert s.count(a) == 1, s.count(a)
b = ("            if kd is not None and __import__('os').environ.get('T3_KNAME'):   # 測定専用: 名前から決めた値(kind_net.label と同じ式)\n"
     "                n_ = (on or '').lower().replace('_', ' '); rv_ = ((0.040, 0.035) if 'white' in n_ else (0.053, 0.052)) if 'bowl' in n_ else (0.053, 0.052) if 'plate' in n_ else ((0.044, 0.139) if 'red' in n_ else (0.049, 0.103) if 'yellow' in n_ else (0.047, 0.110)) if 'mug' in n_ else None\n"
     "                kd = np.array([(0.85 if 'book' in n_ else -0.2 if 'pudding' in n_ else 0.7 if 'salad' in n_ else 0.0) * 0.1, 10.0 if 'book' in n_ else -10.0, 10.0 if 'moka' in n_ else -10.0, 10.0 if 'fry' in n_ else -10.0, 10.0 if rv_ else -10.0, rv_[0] if rv_ else 0.0, rv_[1] if rv_ else 0.0], np.float64)\n")
s = s.replace(a, b + a); open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

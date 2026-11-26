#!/usr/bin/env python3
"""★ 11/24 夜 時間切れの枝の固定行動をやめる: 位置を読むモデルが待ち時間内に答えないとき、固定の行動でなく、行動ヘッドの出力を返す(見当 = 手先の位置。状態は元に戻し、次の step でまた答えを待つ)。
   待ちは 8.0 → 9.0 秒(1 リクエスト 10 秒)。待ち時間内に答えが来る step の動きは 1 ビットも変わらない。 usage: tw_patch.py <policy_server.py|dir>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "tw_patch.py" in s: print("もう入っている"); sys.exit(0)
a = "            try: pk, pl, on, pl0 = self.job.result(timeout=8.0); self.job = None\n            except FutureTimeout: return np.array([0, 0, 0, 0, 0, 0, -1], np.float32)\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, """            try: pk, pl, on, pl0 = self.job.result(timeout=9.0); self.job = None
            except FutureTimeout:   # ★ 11/24 固定の行動は返さない(tw_patch.py): 見当 = 手先の位置で行動ヘッドを 1 回だけ回し、状態は元へ戻す
                _sv = {_k: (list(_v) if isinstance(_v, list) else _v) for _k, _v in self.__dict__.items()}
                try: self.prior = np.r_[e, e]; _y = self.get_action(obs)
                finally: self.__dict__.clear(); self.__dict__.update(_sv)
                return _y
""")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

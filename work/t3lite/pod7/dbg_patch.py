#!/usr/bin/env python3
"""★ 11/22 測定専用(提出の形には当てない): 頭の入力と「終わり」の出力を step ごとに jsonl へ書き出す口。環境変数 T3_DBG=<ファイル> のときだけ働く。
usage: dbg_patch.py <測定用の写しの policy_server.py>"""
import sys
p = sys.argv[1]; s = open(p).read()
if "T3_DBG" in s: print("もう入っている", p); sys.exit(0)
a = "        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)\n"; i = s.index(a)
b = ("        _dbg = __import__('os').environ.get('T3_DBG')\n"
     "        if _dbg:\n"
     "            _l = locals(); open(_dbg, 'a').write(__import__('json').dumps(dict(ins=self.ins[:40], t=self.t, nrq=self.nrq, dl=(float(_l['dl']) if 'dl' in _l else None), dfire=bool(self.dfire), held=bool(held), lf=float(lf), hf=bool(hf), w=round(w, 4), g=float(y[6]),\n"
     "                e=[round(float(v), 3) for v in e], r0=[round(float(v), 3) for v in r0], r1=[round(float(v), 3) for v in r1], prior=[round(float(v), 3) for v in prior[:6]], ncl=self.ncl, dsn=self.dsn)) + '\\n')\n")
s = s[:i] + b + s[i:]; open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

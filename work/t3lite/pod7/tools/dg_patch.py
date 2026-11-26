#!/usr/bin/env python3
"""★ 11/20 学んだ「終わり」の枝に門(head.pt の dgate。work/t3lite/done_fit5.py)を足す書き換え。usage: dg_patch.py <policy_server.py>(その場で書き換える。2 度目は何もしない)
   work/t3sub_s6e_ft23b/policy_server.py と同じ 2 か所(読み込み 2 行・終わり = min(枝, 履歴だけを見る門) の 3 行)。head.pt に dgate が無ければ今までどおり。
   聞き直しそのもの(318 行目〜)は kzp のサーバに元から入っている(s6d 由来)。働くのは model_weights/qwen_req があり、測定の旗 T3_NOFIRE が無いときだけ。"""
import sys
p = sys.argv[1]; s = open(p).read()
if "self.dgate = None" in s: print("もう入っている", p); sys.exit(0)
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
a = '        self.dnet = None\n'
rep(a, a + '        self.dgate = None\n'
    '        if "dgate" in K: self.dgate = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1)).to(dev).eval(); self.dgate.load_state_dict(K["dgate"])   # ★ 11/20 終わりの枝の門(学習。work/t3lite/done_fit5.py): 終わり = min(枝, 履歴だけを見る門)\n')
rep('                dn = bool(float(self.dnet(torch.cat([z, torch.tensor([min(self.ncl, 50) / 50.0, min(self.dsn, 40) / 40.0], device=self.dev, dtype=z.dtype)]))[0]) > 0); self.dfire = dn and not self.dprev; self.dprev = dn\n',
    '                hh = torch.tensor([min(self.ncl, 50) / 50.0, min(self.dsn, 40) / 40.0], device=self.dev, dtype=z.dtype); dl = self.dnet(torch.cat([z, hh]))[0]\n'
    '                if self.dgate is not None: dl = torch.minimum(dl, self.dgate(hh)[0])\n'
    '                dn = bool(float(dl) > 0); self.dfire = dn and not self.dprev; self.dprev = dn\n')
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

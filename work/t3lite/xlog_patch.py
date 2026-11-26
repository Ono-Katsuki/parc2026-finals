#!/usr/bin/env python3
"""★ 11/20 測定専用の写し work/t3sub_s6dx を work/t3sub_s6d から作る(提出には入れない)。「終わり」の枝が摂動の下で誤って立つのを直すための記録:
   T3_XLOG=<file>  頭を通した step ごとに 頭の入力 x(40)・指の出力・履歴・終わりの出力(logit)を 1 行ずつ。reset と聞き直しも 1 行ずつ(試行の境目 = 聞き直しの直後でない reset)
   T3_NOFIRE=1     終わりの出力は計算するが聞き直さない(x の列が枝に依らなくなる = どの枝でも同じ記録の上で「誤って立つ本数」を数えられる)
   T3_HEAD=<pt>    頭 + 枝のファイルを差し替える(枝の候補の対の比較用)
   正解(物と置き先の距離・手と物の距離)は評価側 work/eval_t3_policy.py の PARC_T3_GDUMP が同じ step の観測から残す。突き合わせは work/t3lite/xl_join.py。"""
import shutil, os
src, dst = "work/t3sub_s6d", "work/t3sub_s6dx"
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst, symlinks=True); p = dst + "/policy_server.py"; s = open(p).read(); E = "__import__('os').environ"
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('K = torch.load(D / "head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])', f'K = torch.load({E}.get("T3_HEAD") or D / "head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])')
a = "self.dfire = dn and not self.dprev; self.dprev = dn\n"
rep(a, a + f"""                if {E}.get('T3_XLOG'): open({E}['T3_XLOG'], 'a').write(__import__('json').dumps({{"t": self.t, "nrq": self.nrq, "ncl": self.ncl, "dsn": self.dsn, "g": float(y[6]), "dl": round(float(self.dnet(torch.cat([z, torch.tensor([min(self.ncl, 50) / 50.0, min(self.dsn, 40) / 40.0], device=self.dev, dtype=z.dtype)]))[0]), 4), "x": [round(float(v), 5) for v in x[:40]]}}) + "\\n")   # 測定専用
                if {E}.get('T3_NOFIRE'): self.dfire = False   # 測定専用
""")
a = "            q0, t_, n_, dp_ = self.q0, self.t, self.nrq, self.dprev; self.reset(self.ins)"
rep(a, f"""            if {E}.get('T3_XLOG'): open({E}['T3_XLOG'], 'a').write('{{"req": 1}}\\n')   # 測定専用
""" + a)
a = "        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None\n"
rep(a, f"""        if {E}.get('T3_XLOG'): open({E}['T3_XLOG'], 'a').write('{{"reset": 1, "t": %d}}\\n' % getattr(self, "t", 0))   # 測定専用
""" + a)
a = '        return d3("pick", ans0), d3("place", ans), oname, d3("place", ans0)\n'
rep(a, f"""        if {E}.get('T3_XLOG'): open({E}['T3_XLOG'] + '.ans', 'a').write(__import__('json').dumps({{"req": bool(req), "ans0": ans0, "ans": ans, "ansf": ansf, "room": r, "cm": np.asarray(CM).tolist()}}) + "\\n")   # 測定専用: Qwen の生の答え(画素)と逆投影に使った行列
""" + a)
open(p, "w").write(s); compile(s, p, "exec"); print("patched", dst)

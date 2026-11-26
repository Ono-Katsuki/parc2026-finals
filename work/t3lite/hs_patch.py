#!/usr/bin/env python3
"""★ 11/23 縁つまみ(取っ手つきのマグ): 取っ手の付け根をつままない。rc_patch.py の上に掛ける(同じ網 rimc.pt の 3 つ目の出力を使う。重みに hy の印があるときだけ)。
   根拠: 頭はいつも「手のいる側」の縁へ降りる。取っ手がその側にあると指が壁 + 取っ手の付け根(厚み 15〜24mm)を挟み、掴めない(配布の赤いマグ 10 本中 3 本。うち 2 本は 300 step で失敗)。
   規則(全課題に共通・環境変数は見ない): 網が壁を読めた最初の HSN step の「取っ手の向きの y 成分」(学習した出力[2]。椀は 0)の平均が、手のいる側へ HSTH を超えたら、
        持っていないあいだ、頭に渡す物の見当を −2·u·R ずらす(= 頭は反対側の縁へ行く。u = 手のいる側、R = 種類の網の半径)。決めるのは 1 回だけ(その回の間は持ち越す)。/reset と聞き直しで消える。
        持ったらずらしを外す(本当の見当に戻す = 頭は「反対側から掴んだ」普通の回と同じ入力を見る。置き先への寄せが 2R ずれない)。
        しきい: 検証の家族(学習に無いマグ)で 3 コマ平均・縁の上 6cm 以上: 取っ手が手の側で返す 64%・反対側で誤って返す 0〜1.7%・椀で返す 1.1%(sc_tools/hy_tab.py)。
        最初に壁が読めるのは手が掴む高さの約 10cm 上(閉じる約 30 step 前)なので、反対側へはマグの上を越えて移る。ずらしたら rc は取り直す。
   usage: hs_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "hs_patch.py" in s: print("もう入っている", p); sys.exit(0)
assert "rc_patch.py" in s, "先に rc_patch.py"
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
# 1) 重み: hy の印
rep('self.rimc = _NRef(int(C_["d"]), G=self.nG, p=0.0).to(dev).eval(); self.rimc.load_state_dict(C_["net"])',
    'self.rimc = _NRef(int(C_["d"]), G=self.nG, p=0.0).to(dev).eval(); self.rimc.load_state_dict(C_["net"]); self.hs = bool(C_.get("hy", False))   # hs_patch.py')
rep("        self.rimc = None; self.rc = 0.0; self.rcn = 0; self.rcv = None", "        self.hs = False; self.hsf = 0.0; self.hsn = 0; self.hsa = 0.0; self.HSN = 3; self.HSTH = 0.4   # hs_patch.py: 取っ手の側の判定に使う step 数・しきい(取っ手の向きの y 成分)\n        self.rimc = None; self.rc = 0.0; self.rcn = 0; self.rcv = None")
# 2) _sense: 3 つ目の出力も持つ
rep("self.rcv = (float(v_[0]) / 100.0, float(v_[1]), float(hy))", "self.rcv = (float(v_[0]) / 100.0, float(v_[1]), float(hy), float(v_[2]))")
# 3) 頭の入力
rep("""            _R = float(self.bow[0]) * 0.05; _u = 1.0 if -(r0[1] + self.rc) >= 0 else -1.0; _v = self.rcv
            if (not held""", """            _R = float(self.bow[0]) * 0.05; r0 = r0 + np.r_[0.0, 0.0 if held else self.hsf, 0.0]; _u = 1.0 if -(r0[1] + self.rc) >= 0 else -1.0; _v = self.rcv
            if (self.hs and self.hsn < self.HSN and not held and w > .036 and self.gcmd <= 0 and _v is not None and _v[1] > 0 and abs(_v[2]) < 10 and abs(r0[0]) < .035 and abs(-r0[1] - _u * _R) < .05):   # ★ 11/23 取っ手の側を避ける(hs_patch.py)
                self.hsa += float(_v[3]); self.hsn += 1
                if self.hsn == self.HSN and _u * self.hsa / self.HSN > self.HSTH: self.hsf = -2.0 * _u * _R; r0 = r0 + np.r_[0.0, self.hsf, 0.0]; self.rc = 0.0; self.rcn = 0
            if (not held""")
# 4) reset・定数
rep(" self.rc = 0.0; self.rcn = 0; self.rcv = None;", " self.rc = 0.0; self.rcn = 0; self.rcv = None; self.hsf = 0.0; self.hsn = 0; self.hsa = 0.0;")
# 5) 測定用の写しだけ: 記録
b = "rcn=int(getattr(self, 'rcn', 0)),"
if s.count(b) == 1: s = s.replace(b, b + " rim=int(bool(getattr(self, 'rim', False))), bw=[round(float(v), 3) for v in getattr(self, 'bow', [0, 0])], hsf=round(float(getattr(self, 'hsf', 0.0)), 4), hsn=int(getattr(self, 'hsn', 0)), hsa=round(float(getattr(self, 'hsa', 0.0)), 3),")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

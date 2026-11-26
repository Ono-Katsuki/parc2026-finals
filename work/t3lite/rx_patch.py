#!/usr/bin/env python3
"""★ 11/23 縁つまみ(椀・マグ): 学習した網(rimx.pt。work/t3lite/rimc_train.py --ax)が手首の絵から読んだ「筒の軸 − 手 の横(指に直角)」で、頭に渡す物の見当を横にずらす
   (頭の入力の計算だけ。全課題に共通・環境変数は見ない・重みがあるときだけ)。rc_patch.py(指の閉じる向きの寄せ)の後に当てる。
   根拠: 取っ手つきのマグは body の原点が筒の軸から取っ手の向きへ約 17mm。取っ手が指に直角の向きにあると、手は軸から横へ 17〜20mm ずれて降り、
        斜めの壁を挟んでマグを回し・引きずって支えを 1mm 超押す。rimc1 で閉じる向きを揃えたあとの配布の赤いマグ 10 本: 横のずれが 11mm 以内の回は支えの動き 0.5mm 以下、
        17mm 以上の 2 本(ep1・ep8)だけ 2.3〜4.7mm(records/2026-10-30/r3x.md 11/23 (4)(b))。
   規則: rc_patch と同じ条件(縁の型・回してつまむ型でない・持っていない・指が開いている・直前の指令が開く・網が「壁が指のあいだにある」と出した step)で、
        頭は「見当の横」へ手を置くので、見当の横のずらし rcx = 網の答え −(見当 − 手)の横 を、重み固定の指数平均(0.3)で持つ(±25mm に収める)。
        閉じ始めたら rcx は止めたまま足し続ける。/reset と聞き直しで消える。縁の型でない回・回してつまむ回は何も変わらない。
   usage: rx_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "rx_patch.py" in s: print("もう入っている", p); sys.exit(0)
assert "rc_patch.py" in s, "rc_patch.py を先に当てる"
# 1) 重みの読み込み(あるときだけ)
a = "        self.rynet = None   # ★ 11/22 縁の型の「回してつまむ」網"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, """        self.rimx = None; self.rcx = 0.0; self.rcxn = 0; self.rcxv = None   # ★ 11/23 筒の軸の横の網(rx_patch.py・work/t3lite/rimc_train.py --ax)。重みがあるときだけ
        if (D / "rimx.pt").exists(): C_ = torch.load(D / "rimx.pt", weights_only=False, map_location="cpu"); self.rimx = _NRef(int(C_["d"]), G=self.nG, p=0.0).to(dev).eval(); self.rimx.load_state_dict(C_["net"])
""" + a)
# 2) _sense: rimc と同じ特徴・同じ条件で網を呼ぶ(出力は self.rcxv に置くだけ)
a = "                if self.rimc is not None: v_ = self.rimc("; assert s.count(a) == 1, s.count(a)
s = s.replace(a, """                if self.rimx is not None: x_ = self.rimx(h, torch.cat([(torch.as_tensor(stn, device=self.dev) - self.nmu) / self.nsd, pr], 1))[0].float().cpu().numpy(); self.rcxv = (float(x_[2]) / 100.0, float(x_[1]), float(hy))   # 筒の軸 − 手 の横(手先の座標・m)・壁があるかのロジット
""" + a)
a = "        self.rcv = None\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + "        self.rcxv = None\n")
# 3) 頭の入力: 物の見当を横にずらす(rc の足し込みの後。r0[1] はもう rc 込み)
a = "            r0 = r0 + np.r_[0.0, self.rc, 0.0]\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + """        if self.rimx is not None and self.rim and not self.ryon and not self.fixp:   # ★ 11/23 筒の軸へ横に寄せる(rx_patch.py)
            _R = float(self.bow[0]) * 0.05; _u = 1.0 if -r0[1] >= 0 else -1.0; _v = self.rcxv
            if (not held and w > .036 and self.gcmd <= 0 and _v is not None and _v[1] > 0 and abs(_v[2]) < 10 and abs(r0[0]) < .035 and abs(-(r0[1] - getattr(self, "rc", 0.0)) - _u * _R) < .05):
                _n = float(np.clip(_v[0] - r0[0], -.025, .025)); self.rcx = _n if self.rcxn == 0 else .3 * _n + .7 * self.rcx; self.rcxn += 1
            r0 = r0 + np.r_[self.rcx, 0.0, 0.0]
""")
# 4) reset
b = " self.rc = 0.0; self.rcn = 0; self.rcv = None;"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + " self.rcx = 0.0; self.rcxn = 0; self.rcxv = None;")
# 5) 測定用の写し(T3_DBG の記録がある版)だけ: 記録に rcx を足す
b = "rcn=int(getattr(self, 'rcn', 0)),"
if s.count(b) == 1: s = s.replace(b, b + " rcx=round(float(getattr(self, 'rcx', 0.0)), 4), rcxn=int(getattr(self, 'rcxn', 0)),")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

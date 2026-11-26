#!/usr/bin/env python3
"""★ 11/22 縁つまみ(椀・マグ): 学習した網(rimc.pt。work/t3lite/rimc_train.py)が手首の絵から読んだ「指のあいだの壁の中心」で、頭に渡す物の見当を指の閉じる向きにずらす
   (頭の入力の計算だけ。全課題に共通・環境変数は見ない・重みがあるときだけ)。
   根拠: 取っ手つきのマグは body の原点が筒の軸から 13〜19mm 外れ、補正器(near)は原点を答えるように学習してある。頭は「見当 + 種類の半径」へ手を置くので、
        マグの向き次第で手が壁の 10〜30mm 外に降り、内側の指がマグを引きずって底が支えを 1mm 超押す(done なのに衝突)。
        今夜の形(y4dbg)の配布の赤いマグ 10 本: 外れた 5 本は全部支えが動き、合っていた 5 本は 0。縁つまみ 28 本: 中心から 7mm 以内は厳密成功 13/16、外は 3/11(records/2026-10-30/r3x.md)。
   規則: 縁の型(種類の網)で、回してつまむ型でなく、持っていない・指が開いている(幅 > .036)・自分の直前の指令が開く・網が「壁が指のあいだにある」と出した step に、
        壁の中心 = 手 + s。頭は「見当 + u·R」(u = 手のいる側、R = 種類の網の半径)へ手を置くので、見当のずらし rc = s − u·R −(見当 − 手)を、重み固定の指数平均(0.3)で持つ(±35mm に収める)。
        閉じ始めたら rc は止めたまま足し続ける(頭の入力が飛ばない)。/reset と聞き直しで消える。縁の型でない回・回してつまむ回は何も変わらない。
   ★ 11/23 05:25 上限 C を引数に(既定 .035 = 今までと同じ)。2 個目のマグ(聞き直しのあとの見当は 3.5〜6cm 外れる)で、上限に張り付いた半端な寄せが
     手を壁と壁のあいだでなく奥の壁の真上に置き、指が縁に乗って空を閉じた(off951:1 2 マグ ep7・基準 done 254 → 300)。同じ型で届いた回は掴めている(ep0・+35mm で 300 → done 298)。
     寄せを更新する条件(見当どおりの位置から 5cm 以内)は変えないので、C = .05 が実際の上限。
   ★ 11/23 05:50 上限 5cm(cw)は見送り: 2 マグ ep7 は壁が真ん中(網の読み −1mm・寄せ −42mm)でも空を閉じ、ep0 は +50mm で得が消えた(基準 8 → 7/20)。
     聞き直しのあと(2 個目・掴み直し)の大きい寄せは当てにならない。→ 引数 Q=1 で「聞き直しの前だけ寄せる」(not self.nrq)。聞き直しのあとは基準と同じ入力になる。
   ★★ 11/23 06:20 縁の寄せは見送り(cn も cq も): 厳しい成功(動かす物のほかは 1mm 超動かさない)で読むと 5 組 124 本で 基準 65 → cn 64。
     配布の 2 マグ(off951:1)の 1 個目(聞き直しの前・磁器のマグ)で、寄せ −18〜−25mm が入った 9 本全部で下の皿が 4.7〜12.4mm 動いた(基準は 0 本)。厳しい成功 6 → 2。
     公式の数え方では皿が関心物で外れるので見えていなかった。赤いマグ(12 → 14)・白いマグ(17 → 18)の得より大きい。Q=1 でも 1 個目は同じ。
   usage: rc_patch.py <policy_server.py> [C(m・既定 .035)] [Q(1 = 聞き直しの前だけ・既定 0)]"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
C = float(sys.argv[2]) if len(sys.argv) > 2 else .035
Q = " and not self.nrq" if (len(sys.argv) > 3 and sys.argv[3] == "1") else ""
if "rc_patch.py" in s: print("もう入っている", p); sys.exit(0)
# 1) 重みの読み込み(あるときだけ。形はサーバの _NRef = near と同じ、特徴も near のものを使う)
a = "        self.rynet = None   # ★ 11/22 縁の型の「回してつまむ」網"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, """        self.rimc = None; self.rc = 0.0; self.rcn = 0; self.rcv = None   # ★ 11/22 縁の中心の網(rc_patch.py・work/t3lite/rimc_train.py)。重みがあるときだけ
        if (D / "rimc.pt").exists(): C_ = torch.load(D / "rimc.pt", weights_only=False, map_location="cpu"); self.rimc = _NRef(int(C_["d"]), G=self.nG, p=0.0).to(dev).eval(); self.rimc.load_state_dict(C_["net"])
""" + a)
# 2) _sense: near と同じ特徴・同じ条件で網を呼ぶ(出力は self.rcv に置くだけ。near の答えは変えない)
a = "                q_ = (self.near(h, torch.cat([(torch.as_tensor(stn, device=self.dev) - self.nmu) / self.nsd, pr], 1)) + pr)[0].float().cpu().numpy(); y[0], y[1], y[2] = c_ * q_[0] - s_ * q_[1], s_ * q_[0] + c_ * q_[1], q_[2]"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, """                if self.rimc is not None: v_ = self.rimc(h, torch.cat([(torch.as_tensor(stn, device=self.dev) - self.nmu) / self.nsd, pr], 1))[0].float().cpu().numpy(); self.rcv = (float(v_[0]) / 100.0, float(v_[1]), float(hy))   # 壁の中心(手の中心から、手先の座標の閉じる向き・m)・壁があるかのロジット
""" + a)
a = "        torch = self.torch; st = self._state8(o)[None]; e = st[:, :3]\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + "        self.rcv = None\n")
# 3) 頭の入力: 物の見当を閉じる向きにずらす
a = "        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + f"""        if self.rimc is not None and self.rim and not self.ryon and not self.fixp:   # ★ 11/22 縁の中心へ寄せる(rc_patch.py)
            _R = float(self.bow[0]) * 0.05; _u = 1.0 if -(r0[1] + self.rc) >= 0 else -1.0; _v = self.rcv
            if (not held and w > .036 and self.gcmd <= 0 and _v is not None and _v[1] > 0 and abs(_v[2]) < 10 and abs(r0[0]) < .035 and abs(-r0[1] - _u * _R) < .05{Q}):
                _n = float(np.clip(_v[0] - _u * _R - r0[1], -{C!r}, {C!r})); self.rc = _n if self.rcn == 0 else .3 * _n + .7 * self.rc; self.rcn += 1
            r0 = r0 + np.r_[0.0, self.rc, 0.0]
""")
# 4) reset
b = "self.wmp = None; self.f2p = None; self.f2m = 0.0;"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, b + " self.rc = 0.0; self.rcn = 0; self.rcv = None;")
# 5) 測定用の写し(T3_DBG の記録がある版)だけ: 記録に rc を足す
b = "ncl=self.ncl, dsn=self.dsn)) + '\\n')"
if s.count(b) == 1: s = s.replace(b, "ncl=self.ncl, dsn=self.dsn, rc=round(float(getattr(self, 'rc', 0.0)), 4), rcn=int(getattr(self, 'rcn', 0)), rcv=(None if getattr(self, 'rcv', None) is None else [round(float(v), 4) for v in self.rcv]))) + '\\n')")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p, "C =", C, "Q =", bool(Q))

#!/usr/bin/env python3
"""★ 11/22 提出の形: 縁をつまむ物を、学習した網(model_weights/ry.pt・work/t3lite/ry_net.py)が「回してつまむ」と出したときだけ、手首を回して(指を別の向きに閉じて)つまむ。
   動機: 開いた引き出しの中の椀は、指を y に閉じる今の縁つまみだと外側の指が引き出しの前板・取っ手か戸棚に載って降り切れない(d951・dcl 0/24)。
        手首を 90 度回し指を引き出しの幅の向きに閉じると掴める(向きを外から与えた測定版 ry_patch.py / ry2_patch.py: dcl 16〜18/24・衝突 0)。
   この版は向き・つまむ側・寄せを外から与えない: 種類の網と同じ入力(最初の正面の絵の DINO 格子 + 掴む点の見当)から、学習した網が
        [回してつまむ(ロジット), つまむ側(ロジット。+ = 指の閉じる向き fa の正の側に手 = yaw 90 なら世界の −x の側。手がどちらから来ても同じ), 手首の yaw/90 度, 椀の中心から手の中心まで/0.1m, 指と直角のずらし/0.1m] を出す。全課題共通・t=0 に 1 回・縁の型のときだけ。
        網が「回さない」と出した回・重み ry.pt が無いときは、今の動きとビット一致(入力も出力も触らない)。
   頭は学習し直さない: 頭の入力は手からの相対の量だけ(絶対位置は 0)→ 網の出した目標の yaw の分だけ(固定。手首が回る途中の向きは使わない)入力を −θ 回し、出力の並進を +θ 回して戻すと、頭は「いつもの y の縁つまみ」をしているつもりで回した向きにつまむ。
        ★ 15:37 までの版は θ = 今の手首の向き・つまむ側 = 物から見た手の側 だった → 頭は「手のある側の縁」へ行く作りなので、回る途中で行き先が入れ替わり d951 で 5/24。θ を固定し、側を「行き先の手の位置から見た手の側」にして 9/24(同じ 24 本)。
        寄せ・つまむ側・直角のずらしは、頭に渡す 4 つの相対の量(物・置き場の見当 × 補正後/補正前)を同じ固定のベクトル v だけずらして作る(頭は 縁の半径 R の点へ行く → 手は 物 + 側·d·指の向き + 直角·p̂。
        置き場も同じ v でずれるので、置くときの物の位置は変わらない)。R は種類の網の出す縁の半径。状態の向きは開始時のものを渡す(補正器の NROT と同じ扱い)。
   usage: ry3_patch.py <サーバの .py>(組み立て前の測定用 ps_meas.py でも提出の形の policy_server.py でも)"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read(); assert "rynet" not in s and "ORY" not in s


def one(a):
    assert s.count(a) == 1, (s.count(a), a[:80]); return a


# 1) 網のクラス
a = one('class _YawNet(__import__("torch").nn.Module):')
s = s.replace(a, '''class _RyNet(__import__("torch").nn.Module):   # work/t3lite/ry_net.py RyNet と同じ
    def __init__(s, d=32, w=48, p=0.0):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 5))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))
''' + a)
# 2) 読み込み(重みがあるときだけ)
a = one("        self.fxa = None   # ★ 11/18")
s = s.replace(a, '''        self.rynet = None   # ★ 11/22 縁の型の「回してつまむ」網(work/t3lite/ry_net.py。射影は種類の網と同じ)。重みがあるときだけ
        if (D / "ry.pt").exists(): R_ = torch.load(D / "ry.pt", weights_only=False, map_location="cpu"); self.rynet = _RyNet(int(R_["d"])).to(dev).eval(); self.rynet.load_state_dict(R_["net"])
''' + a)
# 3) 網の呼び出し(_kind と同じ前処理)
a = one("    def _kind(self, raw, pk):")
s = s.replace(a, '''    def _ry(self, raw, pk):   # ★ 11/22 最初の正面の絵 + 掴む位置の見当 → [回してつまむ, つまむ側, yaw/90 度, 寄せ/0.1m, 直角/0.1m]。work/t3lite/ry_net.py と同じ
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            return self.rynet(h, g)[0].float().cpu().numpy()

''' + a)
# 4) t=0: 縁の型のときだけ網を見る
a = one("                rim_ = bool(kd[4] > 0); self.bow = np.array([kd[5] / 0.05, kd[6] / 0.1] if rim_ else [0.0, 0.0], np.float32); self.rim = rim_")
i = s.index(a); j = s.index("\n", i)
s = s[:j] + '''
                if rim_ and self.rynet is not None:   # ★ 11/22 縁の型: 学習した網が「回してつまむ」と出したときだけ、手首の向き・つまむ側・寄せを網の値に(全課題共通。work/t3lite/ry_net.py)
                    _o = self._ry(self.img0, pk)
                    if _o[0] > 0: self.ryon = True; self.yth = 90.0 * float(_o[2]); self.rys = 1.0 if _o[1] > 0 else -1.0; self.ryd = 0.1 * float(_o[3]); self.ryp = 0.1 * float(_o[4]); self.ryR = float(kd[5])''' + s[j:]
# 5) reset
a = one("        self.q0 = None; self.gofs = np.zeros(3); self.rim = False; self.yth = 0.0;")
s = s.replace(a, "        self.ryon = False; self.ryu = 0.0; self.rys = 1.0; self.ryd = 0.0; self.ryp = 0.0; self.ryR = 0.0\n" + a)
# 6) 頭の入力を手先の座標へ(回していない回は元の式のまま)
a = one("        st = self._state8(o).copy(); st[:3] = 0\n"
        "        x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e,")
s = s.replace(a, '''        st = self._state8(o).copy(); st[:3] = 0; r0h, r1h, p0h, p1h = r0, r1, prior[:3] - e, prior[3:6] - e; _th = 0.0
        if self.ryon:   # ★ 11/22 回してつまむ型: 頭は「目標の手首の向き」の座標で動かす(入力を −θ 回し、出力を +θ 回して戻す。θ = 網の出した yaw で固定)。物・置き場の見当は同じ v だけずらす
            _th = float(np.radians(self.yth)); _c, _s = float(np.cos(_th)), float(np.sin(_th)); _r = lambda v: np.r_[_c * v[0] + _s * v[1], -_s * v[0] + _c * v[1], v[2]]
            _fa = np.r_[-np.sin(np.radians(self.yth)), np.cos(np.radians(self.yth)), 0.0]   # 指の閉じる向き(世界)
            if not self.ryu: self.ryu = 1.0 if float((e - prior[:3]) @ _fa) - self.rys * self.ryd > 0 else -1.0   # 手が「行き先の手の位置」のどちら側から来るか(1 回だけ決める。頭は見せた物の、手のある側の縁へ行く)
            _v = (self.ryu * self.ryR - self.rys * self.ryd) * _fa - self.ryp * np.r_[_fa[1], -_fa[0], 0.0]   # 頭は 見当 + ryu·R·fa へ行く → 手 = 物 + rys·d·fa + ryp·p̂(ryu に依らない)
            r0h, r1h, p0h, p1h = _r(r0 - _v), _r(r1 - _v), _r(p0h - _v), _r(p1h - _v)
            st = self._state8({"robot0_eef_pos": o["robot0_eef_pos"], "robot0_eef_quat": self.q0, "robot0_gripper_qpos": o["robot0_gripper_qpos"]}).copy(); st[:3] = 0
        x = np.concatenate([st, r0h, r1h, np.clip(r0h / .03, -1, 1), np.clip(r1h / .03, -1, 1), np.clip(r0h / .012, -1, 1), p0h, p1h,''')
# 7) 頭の出力の並進を世界へ回し戻す
a = "        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)\n        self.pa = y[:3].copy() if self.pa is None else self.AEMA"
k0 = s.index("np.clip(r0h / .012, -1, 1), p0h, p1h,"); k1 = s.index(a, k0); k2 = s.find("\n    def ", k0); assert s.count(a) == 2 and k0 < k1 and (k2 < 0 or k1 < k2), (s.count(a), k0, k1, k2)   # 同じ行が指の型の頭(_fx の側)にもある → 6) で書き換えた頭と同じ関数の中の 1 つだけ
s = s[:k1] + a.replace("\n        self.pa", "\n        if _th: y[0], y[1] = _c * y[0] - _s * y[1], _s * y[0] + _c * y[1]\n        self.pa") + s[k1 + len(a):]
open(p, "w").write(s); compile(s, p, "exec"); print("ok", p)

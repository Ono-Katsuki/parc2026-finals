#!/usr/bin/env python3
"""★ 11/22 測定用: 縁をつまむ物(椀)を、手首を回して(指を別の向きに閉じて)つまむ型を、頭の学習し直しなしで試す。
   動機: 引き出しの中の椀は、指が y に閉じる今の形だと外側の指が引き出しの取っ手(手前)か戸棚の天板(奥)に載って 0.9cm 降り切れない(drw_pinch.py)。
        手首を 90 度回し(指は x = 引き出しの幅の向き)、手を縁の中心から 1.4cm 内へ寄せると、全開の指のまま 9cm 持ち上がる(同・ほかの物 0.0mm)。
   やり方: 頭の入力は手からの相対の量だけ(絶対位置は 0)→ 手先の yaw の分だけ入力を −θ 回し、出力の並進を +θ 回して戻すと、頭は「いつもの y の縁つまみ」をしているつもりで回した向きにつまむ。
          内への寄せは、頭に渡す物の位置を、つまむ側と反対へ δ ずらす(頭は 縁の半径 R の点へ行く → 実際の手は R − δ)。状態の向きは開始時のものを渡す(補正器の NROT と同じ扱い)。
   ★ 2 版(ry2_patch.py): 手のある側は最初に 1 回だけ決める・ずらしは世界で固定して掴む物と置き場所の両方に当てる(頭から見ると手先の点が v だけ先にある)。
      ずらし = 縁の半径 − d なら手のある側の縁を中心から d で、縁の半径 + d なら遠い側の縁を中心から d でつまむ(drw_sweep.py: 遠い側 d 2.6cm が 13/14 状態で持ち上がる。近い側 d 3.9 は 5/15)。
   この台本は「向きと寄せを外から与える」測定版(model_weights/ORY に「yaw[度] 寄せ[cm]」。縁の型のときだけ効く)。提出の形にするなら、向きと寄せは学習した網が出す形にして mk_t3kz.sh に case を足す。
   usage: ry_patch.py <置き場(測定用の写し)>"""
import sys
p = sys.argv[1].rstrip("/") + "/policy_server.py"; s = open(p).read(); assert "ORY" not in s
OS = '__import__("os")'
a1 = "                rim_ = bool(kd[4] > 0); self.bow = np.array([kd[5] / 0.05, kd[6] / 0.1] if rim_ else [0.0, 0.0], np.float32); self.rim = rim_"
b1 = (f"\n                _ry = {OS}.path.join({OS}.path.dirname({OS}.path.abspath(__file__)), \"model_weights\", \"ORY\")   # 測定専用: 縁の型の手首の向きと内への寄せを外から\n"
      f"                if rim_ and {OS}.path.exists(_ry): _v = open(_ry).read().split(); self.yth = float(_v[0]); self.ryd = float(_v[1]) / 100")
i = s.index(a1); j = s.index("\n", i); assert s.count(a1) == 1; s = s[:j] + b1 + s[j:]
a2 = "        self.q0 = None; self.gofs = np.zeros(3); self.rim = False; self.yth = 0.0;"
assert s.count(a2) == 1; s = s.replace(a2, "        self.ryd = 0.0; self.ryu = 0.0\n" + a2)
a3 = ("        st = self._state8(o).copy(); st[:3] = 0\n"
      "        x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e,")
b3 = ("        st = self._state8(o).copy(); st[:3] = 0; r0h, r1h, p0h, p1h = r0, r1, prior[:3] - e, prior[3:6] - e; _th = 0.0\n"
      "        if self.ryd and hy is not None:   # 縁を回してつまむ型: 頭は手先の座標で動かす(入力を −θ 回し、出力を +θ 回して戻す)\n"
      "            _th = float(np.radians(hy)); _c, _s = float(np.cos(_th)), float(np.sin(_th)); _r = lambda v: np.r_[_c * v[0] + _s * v[1], -_s * v[0] + _c * v[1], v[2]]\n"
      "            _fa = np.r_[-np.sin(np.radians(self.yth)), np.cos(np.radians(self.yth)), 0.0]   # 指の閉じる向き(世界・目標の向きで)\n"
      "            if not self.ryu: self.ryu = 1.0 if float((e - prior[:3]) @ _fa) > 0 else -1.0   # 手のある側(最初に決めて変えない)\n"
      "            _v = self.ryu * self.ryd * _fa   # 頭には「手先 + v」の点を動かしているように見せる(掴む物・置き場所の相対の量を全部同じだけずらす)。v = 縁の半径 + d なら実際の手は遠い側の、中心から d の所\n"
      "            r0h, r1h, p0h, p1h = _r(r0 - _v), _r(r1 - _v), _r(p0h - _v), _r(p1h - _v)\n"
      "            st = self._state8({\"robot0_eef_pos\": o[\"robot0_eef_pos\"], \"robot0_eef_quat\": self.q0, \"robot0_gripper_qpos\": o[\"robot0_gripper_qpos\"]}).copy(); st[:3] = 0\n"
      "        x = np.concatenate([st, r0h, r1h, np.clip(r0h / .03, -1, 1), np.clip(r1h / .03, -1, 1), np.clip(r0h / .012, -1, 1), p0h, p1h,")
assert s.count(a3) == 1; s = s.replace(a3, b3)
a4 = "        y[6] = 1.0 if y[6] > 0 else -1.0; y = np.clip(y, -1, 1).astype(np.float64)\n        self.pa = y[:3].copy() if self.pa is None else self.AEMA * y[:3] + (1 - self.AEMA) * self.pa; y[:3] = self._slew(self.pa)   # 並進だけ指数平均(全課題共通)"
assert s.count(a4) == 1
s = s.replace(a4, a4.replace("\n        self.pa", "\n        if _th: y[0], y[1] = _c * y[0] - _s * y[1], _s * y[0] + _c * y[1]\n        self.pa"))
open(p, "w").write(s); compile(s, p, "exec"); print("ok", p)

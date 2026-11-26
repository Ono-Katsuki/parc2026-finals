#!/usr/bin/env python3
"""★ 11/24 「持っている」を学習した網 hnet で読む(手書きの把持の計算を使わない形)。
   手書きの held = (lf > 0 or hf) and w > lo の直後で、網(指の幅・自分の直前の指の指令・手の高さの直近 8 step と浮きの読み lf → 確率)の値で held と hf を置き換える。
   網は本当の物の位置から作った正解で学習(work/t3lite/hnet/build.py・train.py)。全課題共通。重みは model_weights/hnet.pt(無ければ従来のまま)。
   usage: hn_patch.py <policy_server.py|dir>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "hn_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        held = (lf > 0 or hf) and w > lo; self.hwp = bool(held)\n"; assert s.count(a) == 1
s = s.replace(a, a + """        if self.hnet is not None:   # ★ 11/24 持ちの読みを学習した網で(hn_patch.py)。手書きの held・hf は使わない
            _q = np.asarray(o["robot0_gripper_qpos"], np.float64); self.hbuf.append((float(_q[0] - _q[1]), float(_q[0]), float(_q[1]), float(self.gcmd), float(e[2]), float(e[0]), float(e[1]))); self.hbuf = self.hbuf[-8:]
            _f = []
            for _k in range(8):
                _a = self.hbuf[max(len(self.hbuf) - 1 - _k, 0)]; _b = self.hbuf[len(self.hbuf) - 1 - _k] if _k < len(self.hbuf) else None
                _c = _a[3] if _k < len(self.hbuf) else -1.0
                _f += [_a[0], _a[1], _a[2], _c, _a[4] - float(e[2])] + ([_a[5] - float(e[0]), _a[6] - float(e[1])] if self.hnet[6] else [])
            _f += [float(np.clip(lf / 10.0, -2, 2)), float(lf > 0)] + ([self.hprev] if self.hnet[3] else [])
            with self.torch.no_grad(): _pz = float(self.hnet[0](self.torch.tensor((np.asarray(_f, np.float32) - self.hnet[1]) / self.hnet[2]))[0])
            self.hs = self.hnet[4] * self.hs + (1.0 - self.hnet[4]) * (1.0 / (1.0 + float(np.exp(-_pz))))   # 確率に固定の重みの指数平均
            held = self.hs > self.hnet[5]; hf = held; self.hwp = bool(held); self.hprev = float(held)
""")
b = '        if (D / "ry.pt").exists():'; assert s.count(b) == 1
s = s.replace(b, """        self.hnet = None
        if (D / "hnet.pt").is_file():
            H_ = torch.load(D / "hnet.pt", weights_only=False, map_location="cpu"); n_ = torch.nn.Sequential(torch.nn.Linear(int(H_["d"]), 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); n_.load_state_dict(H_["net"]); self.hnet = (n_.eval(), H_["mu"].astype("float32"), H_["sd"].astype("float32"), bool(H_.get("prev", False)), float(H_.get("ema", 0.0)), float(H_.get("th", 0.5)), bool(H_.get("xy", False)))
""" + b)
c = "        self.crn = 0\n"; assert s.count(c) == 1; s = s.replace(c, c + "        self.hbuf = []; self.hprev = 0.0; self.hs = 0.0\n")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

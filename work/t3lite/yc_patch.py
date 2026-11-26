#!/usr/bin/env python3
"""★ 11/20 切り出し版の向きの網(yaw_crop.py)をサーバへ入れる書き換え。usage: yc_patch.py <policy_server.py>(その場で書き換える。2 度目は何もしない)
   重み model_weights/yc_{book,mk,fp}.pt があるものだけ切り出し版を使い、無ければ今までの網のまま(環境変数は見ない)。
   切り出しの中心 = 掴む点の見当をカメラ行列(_ask が使ったもの)で画面へ写した所。画面の外なら今までの網へ。
   網の答え(画面の上の向き)は同じ行列で世界の向きへ戻す。本・モカは 物の向き + 90 を ±90 に畳んで手先の目標に(yaw_net.py と同じ決まり)。"""
import sys
p = sys.argv[1]; s = open(p).read()
if "_YCHead" in s: print("もう入っている", p); sys.exit(0)
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
# 1) 読み込み
rep('        self.fxa = None   # ★ 11/18 物の種類ごとの扱いを決める網\n',
    '        self.fxa = None   # ★ 11/18 物の種類ごとの扱いを決める網\n'
    '        self.yc = {}; self.CM = None   # ★ 11/20 切り出し版の向きの網(work/t3lite/yaw_crop.py)。物のまわりだけを切り出して画面の上の向きを読み、カメラ行列で世界の向きへ戻す\n'
    '        for k_ in ("book", "mk", "fp"):\n'
    '            if (D / f"yc_{k_}.pt").exists():\n'
    '                c_ = torch.load(D / f"yc_{k_}.pt", weights_only=False, map_location="cpu"); n_ = _YCHead(no=4 if c_["ctr"] else 2).to(dev).eval(); n_.load_state_dict(c_["net"]); self.yc[k_] = (n_, 1 if c_["full"] else 2, float(c_["half"]), int(c_["res"]), float(c_.get("cs", 1.0)))\n')
# 2) _ask が使った行列を覚える
a = '        if getattr(self, "camn", None) is not None: CM = self._camm(raw)\n'
i = s.index(a); j = s.index("\n", i + len(a)) + 1   # 次の行(測定専用の T3_CAMF)の後ろ
assert "T3_CAMF" in s[i + len(a):j]; s = s[:j] + '        self.CM = np.asarray(CM, np.float64)\n' + s[j:]
# 3) 読む関数
rep('    def _kind(self, raw, pk):',
    '    def _yc(self, raw, pk, key):   # ★ 11/20 切り出し版: 最初の正面の絵 + 掴む位置の見当 → (物の向き[度。本・モカは 180 度の周期], 中心の xy か None)。見当が画面の外なら None(今までの網へ)\n'
    '        import math\n'
    '        torch = self.torch; net, K, half, RES, CS = self.yc[key]; CM = self.CM; H, W = raw.shape[:2]\n'
    '        if CM is None: return None\n'
    '        q = CM @ np.r_[np.asarray(pk[:3], np.float64), 1.0]\n'
    '        if q[2] <= 1e-6: return None\n'
    '        u, v = q[0] / q[2], q[1] / q[2]\n'
    '        if not (0 <= u < W and 0 <= v < H): return None\n'
    '        A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]) / q[2]\n'
    '        with torch.no_grad():\n'
    '            x = torch.as_tensor(np.ascontiguousarray(raw[::-1]), device=self.dev).permute(2, 0, 1)[None].float() / 255\n'
    '            th = torch.zeros(1, 2, 3, device=self.dev); th[0, 0, 0] = half * 2.0 / W; th[0, 1, 1] = half * 2.0 / H; th[0, 0, 2] = (u + 0.5) * 2.0 / W - 1; th[0, 1, 2] = (v + 0.5) * 2.0 / H - 1\n'
    '            cr = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(th, (1, 3, RES, RES), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)\n'
    '            h = self.dino(pixel_values=(cr - self.MEAN) / self.STD).last_hidden_state[:, 1:].float().reshape(1, RES // 14, RES // 14, -1).permute(0, 3, 1, 2)\n'
    '            y = net(h)[0].float().cpu().numpy().astype(np.float64)\n'
    '        ph = math.atan2(y[1], y[0]) / K\n'
    '        try: wd = np.linalg.solve(A, np.array([math.cos(ph), math.sin(ph)]))\n'
    '        except np.linalg.LinAlgError: return None\n'
    '        ctr = None\n'
    '        if len(y) >= 4:\n'
    '            u2, v2 = u + y[2] * half / CS, v + y[3] * half / CS; z_ = float(pk[2])\n'
    '            A2 = np.array([[CM[0, 0] - u2 * CM[2, 0], CM[0, 1] - u2 * CM[2, 1]], [CM[1, 0] - v2 * CM[2, 0], CM[1, 1] - v2 * CM[2, 1]]]); b2 = -np.array([(CM[0, 2] - u2 * CM[2, 2]) * z_ + CM[0, 3] - u2 * CM[2, 3], (CM[1, 2] - v2 * CM[2, 2]) * z_ + CM[1, 3] - v2 * CM[2, 3]])\n'
    '            try: ctr = np.linalg.solve(A2, b2)\n'
    '            except np.linalg.LinAlgError: return None\n'
    '        return math.degrees(math.atan2(wd[1], wd[0])), ctr\n'
    '\n'
    '    def _kind(self, raw, pk):')
# 4) 使う所(柄・モカ・本)
rep('                    fy, dc = self._fp(self.img0, pk); self.prior',
    '                    fy, dc = self._fp(self.img0, pk); yc_ = self._yc(self.img0, pk, "fp") if "fp" in self.yc else None\n'
    '                    if yc_ is not None: fy, dc = yc_[0], yc_[1] - np.asarray(pk[:2], np.float64)\n'
    '                    self.prior')
rep('                if kd[2] > 0: self.yth = self._yaw(self.img0, pk, self.yawmk)\n'
    '                elif kd[1] > 0: self.yth = self._yaw(self.img0, pk)\n',
    '                if kd[2] > 0: yc_ = self._yc(self.img0, pk, "mk") if "mk" in self.yc else None; self.yth = float(np.clip((yc_[0] + 180.0) % 180.0 - 90.0, -80.0, 80.0)) if yc_ is not None else self._yaw(self.img0, pk, self.yawmk)\n'
    '                elif kd[1] > 0: yc_ = self._yc(self.img0, pk, "book") if "book" in self.yc else None; self.yth = float(np.clip((yc_[0] + 180.0) % 180.0 - 90.0, -80.0, 80.0)) if yc_ is not None else self._yaw(self.img0, pk)\n')
# 5) 網の定義
rep('class _KindNet(__import__("torch").nn.Module):',
    'class _YCHead(__import__("torch").nn.Module):   # work/t3lite/yaw_crop.py Head と同じ\n'
    '    def __init__(s, d=384, w=96, p=0.0, no=2):\n'
    '        nn = __import__("torch").nn\n'
    '        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d, w, 1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 2, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(2 * w, 96), nn.GELU(), nn.Linear(96, no))\n'
    '    def forward(s, f):\n'
    '        torch = __import__("torch"); x = s.c(f); a = torch.softmax(s.att(x).flatten(2), -1); y = s.o(torch.cat([(x.flatten(2) * a[:, k:k + 1]).sum(-1) for k in range(2)], 1)); return torch.cat([y[:, :2] / (y[:, :2].norm(dim=1, keepdim=True) + 1e-6), y[:, 2:]], 1)\n'
    '\n\n'
    'class _KindNet(__import__("torch").nn.Module):')
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

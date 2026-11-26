import sys, re
p = sys.argv[1]; s = open(p).read(); L = s.split("\n")
i0 = next(i for i, l in enumerate(L) if 'if self.GOFS and "book" in' in l); i1 = next(i for i, l in enumerate(L) if l.lstrip().startswith('elif "book" in (on or "").lower() and pk is not None'))
new = '''            kd = self._kind(self.img0, pk) if (pk is not None and self.img0 is not None) else None   # ★ 11/18 物の名前の分岐をやめ、学習した網が最初の絵と掴む点の見当から [掴む高さのずれ m, 本の向きの網を使う, モカの向きの網を使う, 柄を掴む型] を出す(work/t3lite/kind_net.py)
            if kd is not None:
                rim_ = bool(kd[4] > 0); self.bow = np.array([kd[5] / 0.05, kd[6] / 0.1] if rim_ else [0.0, 0.0], np.float32); self.rim = rim_   # 縁の半径・上端の高さも網から(名前の表 _rvis は使わない)
                if self.GOFS: self.gofs = np.array([0.0, 0.0, float(kd[0])])
                if self.FRY and kd[3] > 0:   # 柄を掴む型(網が中心と柄の向きを 1 回で読む。work/t3lite/mini4.py FPNET・fixp と同じ)
                    import math
                    fy, dc = self._fp(self.img0, pk); self.prior = np.r_[self.prior[:2] + dc, self.prior[2:]]; u_ = np.array([math.cos(math.radians(fy)), math.sin(math.radians(fy))])
                    self.gofs = np.r_[u_ * 0.15, 0.01]; self.pofs = np.r_[u_ * 0.15, 0.0]; self.fixp = True; self.yth = float(np.clip((fy + 90.0) % 180.0 - 90.0, -80.0, 80.0))
                if kd[2] > 0: self.yth = self._yaw(self.img0, pk, self.yawmk)
                elif kd[1] > 0: self.yth = self._yaw(self.img0, pk)'''.split("\n")
L[i0:i1 + 1] = new
j = next(i for i, l in enumerate(L) if l.lstrip().startswith("def _fp(self, raw, pk)"))
L[j:j] = '''    def _kind(self, raw, pk):   # ★ 11/18 最初の正面の絵 + 掴む位置の見当 → [掴む高さのずれ m, 本, モカ, 柄](後ろ 3 つはロジット)。work/t3lite/kind_net.py と同じ
        torch = self.torch; G = self.yG
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = ((self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.ypmu) @ self.yP.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / self.ysc
            g = torch.as_tensor(((np.asarray(pk[:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None], device=self.dev)
            y = self.kindnet(h, g)[0].float().cpu().numpy()
        return np.r_[float(y[0]) * 0.1, y[1:5], float(y[5]) * 0.05, float(y[6]) * 0.1]
'''.split("\n")
j = next(i for i, l in enumerate(L) if l.lstrip().startswith("self.yawmk = _YawNet("))
L.insert(j + 1, '        K_ = torch.load(D / "kind.pt", weights_only=False, map_location="cpu"); self.kindnet = _KindNet(int(K_["d"])).to(dev).eval(); self.kindnet.load_state_dict(K_["net"])   # ★ 11/18 物の種類ごとの扱いを決める網')
j = next(i for i, l in enumerate(L) if l.startswith("class _YawNet("))
L[j:j] = '''class _KindNet(__import__("torch").nn.Module):   # work/t3lite/kind_net.py KindNet と同じ
    def __init__(s, d=32, w=48, p=0.0):
        nn = __import__("torch").nn
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(d + 3, w, 3, padding=1), nn.GELU(), nn.Dropout2d(p / 2), nn.Conv2d(w, w, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(w, 1, 1); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(w + 3, 64), nn.GELU(), nn.Linear(64, 7))
    def forward(s, f, g):
        torch = __import__("torch")
        x = s.c(torch.cat([f, g[:, :, None, None].expand(-1, -1, f.shape[2], f.shape[3])], 1)); a = torch.softmax(s.att(x).flatten(2), -1); return s.o(torch.cat([(x.flatten(2) * a).sum(-1), g], 1))'''.split("\n")
open(p, "w").write("\n".join(L))

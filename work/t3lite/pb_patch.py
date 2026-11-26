#!/usr/bin/env python3
"""★ 11/23 探針(測定用の写しだけ。提出の形には入れない・動きは 1 ビットも変えない): 持っている step ごとに、頭の入力を 1 つずつ変えたら
   頭の出力(上下 y[2]・指 y[6])がどう変わるかを T3_DBG の記録に足す(pb)。「離さないで粘る」のがどの入力のせいかを、頭そのものに聞く。
   変える入力:
     k3.5 / k2 / k1 / k0 = 着地(zp_patch.py)と同じ置き換えを K を変えて(ZL → min(ZL, 置き場 + K)。下限と「ZL − 手」の両方)
     lf0 / lfm            = 浮きの読み lf を 0 / −5 に
     m0                   = 置き場の見当を物の真下へ(水平のずれ 0)
     k2m0 / k2lf0         = 組み合わせ
   b = 何も変えない(記録の g と同じになるはず = 探針の入力の作りの検算)。oz = クランプの前の「物 − 置き場」の高さ[m]。
   usage: pb_patch.py <policy_server.py|dir>"""
import sys
p = sys.argv[1]; p = p if p.endswith(".py") else p.rstrip("/") + "/policy_server.py"; s = open(p).read()
if "pb_patch.py" in s: print("もう入っている", p); sys.exit(0)
a = "        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e\n"; assert s.count(a) == 1, s.count(a)
s = s.replace(a, "        _ohr = float(oh[2])   # 探針(pb_patch.py): クランプの前の物の高さ\n" + a)
b = "        _dbg = __import__('os').environ.get('T3_DBG')\n"; assert s.count(b) == 1, s.count(b)
s = s.replace(b, """        _pb = None
        if __import__('os').environ.get('T3_DBG') and held:   # 探針(pb_patch.py)。頭を余分に呼ぶだけで、状態も出力も変えない
            _rr = (lambda v: _r(v - _v)) if self.ryon else (lambda v: v)
            def _px(a0, a1, zl, l):
                a0h, a1h = _rr(a0), _rr(a1)
                xx = np.concatenate([st, a0h, a1h, np.clip(a0h / .03, -1, 1), np.clip(a1h / .03, -1, 1), np.clip(a0h / .012, -1, 1), p0h, p1h,
                                     [zl, np.tanh(l), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], self.bow,
                                     [float(self.opn), float(wst), float(held)], np.zeros(self.hd - 40)]).astype(np.float32)
                with torch.no_grad(): yy = self.head((torch.as_tensor(xx, device=self.dev) - self.h_mu) / self.h_sd).float().cpu().numpy()
                return [round(float(yy[2]), 2), round(float(yy[6]), 2)]
            _tzp = float(e[2] + r1[2]); _pb = {"b": _px(r0, r1, self.ZL - e[2], lf), "oz": round(_ohr - _tzp, 3), "dd": round(float(self.ZL - _tzp), 3)}
            for _k in (.035, .02, .01, 0.0):
                _z = min(self.ZL, _tzp + _k); _a = np.array(r0, dtype=float); _a[2] = max(_ohr, _z + .03) - e[2]; _pb["k%g" % (_k * 100)] = _px(_a, r1, _z - e[2], lf)
            _pb["lf0"] = _px(r0, r1, self.ZL - e[2], 0.0); _pb["lfm"] = _px(r0, r1, self.ZL - e[2], -5.0)
            _b = np.array(r1, dtype=float); _b[:2] = r0[:2]; _pb["m0"] = _px(r0, _b, self.ZL - e[2], lf)
            _z = min(self.ZL, _tzp + .02); _a = np.array(r0, dtype=float); _a[2] = max(_ohr, _z + .03) - e[2]
            _pb["k2m0"] = _px(_a, _b, _z - e[2], lf); _pb["k2lf0"] = _px(_a, r1, _z - e[2], 0.0)
""" + b)
c = "lf=float(lf), hf=bool(hf),"; assert s.count(c) == 1, s.count(c)
s = s.replace(c, c + " pb=_pb,")
open(p, "w").write(s); compile(s, p, "exec"); print("書き換えた", p)

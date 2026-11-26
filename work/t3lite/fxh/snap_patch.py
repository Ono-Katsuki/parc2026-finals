#!/usr/bin/env python3
"""★ 11/22 測定専用(提出の形には当てない): 最初の答えを受け取った時点の「最初の正面の絵・掴む点の見当・種類の網の出力・指示文・ry 網の出力」を 1 本 1 ファイルで書き出す口。
   環境変数 T3_DBG=<ファイル> のときだけ働き、<ファイル>.snap/<通し番号>.npz に書く。
   用途: 全重ねの通しと同じ入力(本当の Qwen の見当つき)で、ry 網の候補を GPU なし・sim なしで何度でも比べる(work/t3lite/fxh/ry_snap.py)。
   usage: snap_patch.py <policy_server.py>"""
import sys
p = sys.argv[1]; s = open(p).read()
if ".snap" in s: print("もう入っている", p); sys.exit(0)
a = "                rim_ = bool(kd[4] > 0); self.bow = np.array([kd[5] / 0.05, kd[6] / 0.1] if rim_ else [0.0, 0.0], np.float32); self.rim = rim_"
assert s.count(a) == 1; i = s.index(a); j = s.index("\n", i)
s = s[:j] + '''
                _sd = __import__('os').environ.get('T3_DBG')   # ★ 測定専用(snap_patch.py)
                if _sd:
                    __import__('os').makedirs(_sd + '.snap', exist_ok=True); self._sn = getattr(self, '_sn', 0) + 1
                    np.savez_compressed(f"{_sd}.snap/{self._sn:04d}.npz", img=self.img0, pk=np.asarray(pk, np.float32), kd=np.asarray(kd, np.float32), ins=str(self.ins), nrq=int(self.nrq), o=(self._ry(self.img0, pk) if self.rynet is not None else np.zeros(5, np.float32)))''' + s[j:]
open(p, "w").write(s); compile(s, p, "exec"); print("ok", p)

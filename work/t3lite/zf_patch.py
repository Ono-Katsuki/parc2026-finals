"""★ 11/21 測定専用: 提出の形の policy_server.py に「持っている間の物の高さの床」(既定 ZL + .03)を環境変数 T3_ZFLOOR で変える口を足した写しを作る。
   既定値は .03 のまま = 環境変数なしなら元と同じ動き。この写しは zip にしない(採るなら既定値を書き換えた版を mk_t3kz.sh で作る)。
   usage: zf_patch.py <元の提出の形の dir> <写しの dir(work/ の直下)>"""
import os, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
assert not dst.exists(), f"{dst} が既にある"
s = (src / "policy_server.py").read_text()
a = "oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e"
b = "oh[2] = max(oh[2], self.ZL + self.ZFL) if held else min(oh[2], self.ZL + .01); r0 = oh - e"
c = "    ZC = 0.005 "
assert s.count(a) == 1 and s.count(c) == 1, (s.count(a), s.count(c))
s = s.replace(a, b).replace(c, '    ZFL = float(__import__("os").environ.get("T3_ZFLOOR", .03))   # ★ 測定専用の口(zf_patch.py)\n' + c)
dst.mkdir(); (dst / "policy_server.py").write_text(s); shutil.copy(src / "requirements.txt", dst / "requirements.txt"); os.symlink(src / "model_weights", dst / "model_weights")
print("写し", dst, "行数", s.count("\n"))

#!/usr/bin/env python3
"""★ 11/05 提出 zip の policy_server.py だけを差し替える(9GB を書き直さない)。新しい版を末尾に足し、中央ディレクトリから古い版を外す。
usage: python swap_server.py <zip> <新しい policy_server.py>"""
import sys, zipfile
from pathlib import Path
new = Path(sys.argv[2]).read_bytes(); compile(new, "policy_server.py", "exec")
with zipfile.ZipFile(sys.argv[1], "a", compression=zipfile.ZIP_DEFLATED) as z:
    old = z.getinfo("policy_server.py"); z.filelist.remove(old); del z.NameToInfo["policy_server.py"]
    z.writestr("policy_server.py", new)
with zipfile.ZipFile(sys.argv[1]) as z:
    assert z.read("policy_server.py") == new and [i.filename for i in z.infolist()].count("policy_server.py") == 1
print("SWAP_OK", len(new))

#!/usr/bin/env python3
"""HF の 2 つの expert の置き場の中身(名前・大きさ)と MANIFEST を並べる(重みは落とさない)。
usage: exp_manifest_cmp.py <repoA> <tokA> <dirA> <repoB> <tokB> <dirB>"""
import json, sys
from pathlib import Path
from huggingface_hub import HfFileSystem
def rd(repo, tok, d):
    fs = HfFileSystem(token=Path(f"~/.hf_token_{tok}").expanduser().read_text().strip()); R = f"datasets/{repo}/{d}"
    ls = {Path(x["name"]).name: x["size"] for x in fs.ls(R, detail=True)}
    man = None
    for n in ls:
        if n.upper().startswith("MANIFEST"):
            with fs.open(f"{R}/{n}", "rb") as f: man = json.loads(f.read())
    return ls, man
a, ma = rd(*sys.argv[1:4]); b, mb = rd(*sys.argv[4:7])
print("A", sum(a.values()), a); print("B", sum(b.values()), b)
for k in sorted(set(ma or {}) | set(mb or {})):
    va, vb = (ma or {}).get(k), (mb or {}).get(k)
    sa, sb = json.dumps(va, ensure_ascii=False)[:150], json.dumps(vb, ensure_ascii=False)[:150]
    print(("同じ " if va == vb else "違う ") + k, "|", sa, "|", "" if va == vb else sb)
print("EXP_CMP_DONE")

#!/usr/bin/env python3
"""HF の 1 ファイル/1 dir を落とす(キャッシュを作らない)。hf_get.py と同じだが、リポとトークンの名前を引数で渡す。
usage: hf_get2.py <datasets のリポ 例 katsukiono/parc2026-box> <トークンの名前 例 main> <repo 内パス> <出力先>"""
import shutil, sys
from pathlib import Path
from huggingface_hub import HfFileSystem
R = f"datasets/{sys.argv[1]}/"
fs = HfFileSystem(token=Path(f"~/.hf_token_{sys.argv[2]}").expanduser().read_text().strip())
def get(p, o):
    o.parent.mkdir(parents=True, exist_ok=True)
    with fs.open(R + p, "rb", block_size=1 << 25) as r, open(o, "wb") as w:
        shutil.copyfileobj(r, w, 1 << 25)
    print(p, o.stat().st_size, flush=True)
if fs.isdir(R + sys.argv[3]):
    for x in fs.ls(R + sys.argv[3], detail=False):
        get(x[len(R):], Path(sys.argv[4]) / Path(x).name)
else:
    get(sys.argv[3], Path(sys.argv[4]))

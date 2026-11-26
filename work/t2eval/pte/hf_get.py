#!/usr/bin/env python3
"""HF の 1 ファイル/1 dir を落とす(キャッシュを作らない)。usage: hf_get.py <repo 内パス> <出力先>"""
import shutil, sys
from pathlib import Path
from huggingface_hub import HfFileSystem
R = "datasets/HF_MODELS_USER/parc2026-models/"
fs = HfFileSystem(token=Path("~/.hf_token_models").expanduser().read_text().strip())
def get(p, o):
    o.parent.mkdir(parents=True, exist_ok=True)
    with fs.open(R + p, "rb", block_size=1 << 25) as r, open(o, "wb") as w:
        shutil.copyfileobj(r, w, 1 << 25)
    print(p, o.stat().st_size, flush=True)
if fs.isdir(R + sys.argv[1]):
    for x in fs.ls(R + sys.argv[1], detail=False):
        get(x[len(R):], Path(sys.argv[2]) / Path(x).name)
else:
    get(sys.argv[1], Path(sys.argv[2]))

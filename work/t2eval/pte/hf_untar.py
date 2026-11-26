#!/usr/bin/env python3
"""HF の tar を保存せずに流しながら展開(Mac の空きが少ないため)。usage: hf_untar.py <repo 内 tar> <出力 dir>。印 UNTAR_DONE"""
import sys, tarfile
from pathlib import Path
from huggingface_hub import HfFileSystem
R = "datasets/HF_MODELS_USER/parc2026-models/"
fs = HfFileSystem(token=Path("~/.hf_token_models").expanduser().read_text().strip())
o = Path(sys.argv[2]); o.mkdir(parents=True, exist_ok=True); n = 0
with fs.open(R + sys.argv[1], "rb", block_size=1 << 25) as r, tarfile.open(fileobj=r, mode="r|") as t:
    for m in t:
        t.extract(m, o, filter="data"); n += 1
        if n % 500 == 0: print(n, m.name[:80], flush=True)
print("UNTAR_DONE", sys.argv[1], n, flush=True)

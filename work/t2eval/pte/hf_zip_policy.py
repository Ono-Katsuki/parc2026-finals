#!/usr/bin/env python3
"""★ 11/05 HF の提出 zip から model_weights/policy/ だけを、zip を置かずに取り出す(無圧縮なので Range で読める・CRC は読み終わりに zipfile が確かめる)。
usage: python hf_zip_policy.py <repo 内の zip のパス> <出力 dir>"""
import os, shutil, sys, zipfile
from pathlib import Path
from huggingface_hub import HfFileSystem
fs = HfFileSystem(token=Path("~/.hf_token_models").expanduser().read_text().strip())
out = Path(sys.argv[2]); P = "model_weights/policy/"
with fs.open("datasets/HF_MODELS_USER/parc2026-models/" + sys.argv[1], "rb", block_size=1 << 20) as f, zipfile.ZipFile(f) as z:
    for i in z.infolist():
        if i.filename.startswith(P) and not i.is_dir():
            d = out / i.filename[len(P):]; d.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as r, open(d, "wb") as w:
                shutil.copyfileobj(r, w, 1 << 25)
            print(i.filename, i.file_size, flush=True)
print("ZIP_POLICY_DONE", flush=True)

#!/usr/bin/env python3
"""★ 11/21 手元の 1 ファイルを HF の私設リポ(datasets)へ上げる。usage: hf_put1.py <リポ> <トークンの名前> <手元のファイル> <repo 内パス>   印 HF_PUT_DONE"""
import sys
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi(token=Path(f"~/.hf_token_{sys.argv[2]}").expanduser().read_text().strip())
api.upload_file(path_or_fileobj=sys.argv[3], path_in_repo=sys.argv[4], repo_id=sys.argv[1], repo_type="dataset", commit_message=f"relay {Path(sys.argv[4]).name}")
print("HF_PUT_DONE", sys.argv[4], Path(sys.argv[3]).stat().st_size)

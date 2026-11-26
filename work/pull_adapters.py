#!/usr/bin/env python3
"""提出モデルを Mac で焼くためのアダプタを HF から取る。"--" は "__" に置換されている。"""
import os, sys
from huggingface_hub import HfApi, hf_hub_download
RID = "katsukiono/parc2026-box"
DST = os.path.expanduser("~/dev/PARC2026_pre/work/adapters")
api = HfApi()
files = api.list_repo_files(RID, repo_type="dataset")
for leg, ck in [("f5rep", "ckpt_27000"), ("t3oft", "ckpt_27000"), ("t3oft2", "ckpt_18000")]:
    pre = f"runs/{leg}/{ck}/"
    got = [f for f in files if f.startswith(pre)]
    if not got:
        print("★ HF に無い:", pre); sys.exit(1)
    d = os.path.join(DST, leg, ck); os.makedirs(d, exist_ok=True)
    for f in got:
        p = hf_hub_download(RID, f, repo_type="dataset", local_dir="/tmp/hfdl")
        os.replace(p, os.path.join(d, os.path.basename(f).replace("__", "--")))
    print(f"  {leg}/{ck}: {len(got)} files", flush=True)
print("ADAPTERS_DONE")

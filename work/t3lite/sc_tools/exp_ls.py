#!/usr/bin/env python3
"""HF の expert の置き場を並べ、MANIFEST の dtype と大きさを出す。usage: exp_ls.py <repo> <tok> <親 dir>…"""
import json, sys
from pathlib import Path
from huggingface_hub import HfFileSystem
fs = HfFileSystem(token=Path(f"~/.hf_token_{sys.argv[2]}").expanduser().read_text().strip())
for d in sys.argv[3:]:
    R = f"datasets/{sys.argv[1]}/{d}"
    for x in sorted(fs.ls(R, detail=True), key=lambda x: x["name"]):
        n = Path(x["name"]).name
        if x["type"] != "directory": print(" ", d, n, x["size"]); continue
        try:
            with fs.open(f"{x['name']}/MANIFEST.json", "rb") as f: m = json.loads(f.read())
            print(" ", d, n, m.get("expert_dtypes"), m.get("model_safetensors_bytes"), m.get("digest_nonexpert", "")[:8], m.get("ckpt"))
        except Exception as e: print(" ", d, n, "MANIFEST 無し", type(e).__name__)
print("EXP_LS_DONE")

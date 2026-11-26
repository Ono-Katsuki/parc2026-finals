#!/usr/bin/env python3
"""HF katsukiono/parc2026-box:runs/pod1120 の中身を名前・大きさ・更新時刻で並べる(読むだけ)。"""
import sys
from pathlib import Path
from huggingface_hub import HfFileSystem
fs = HfFileSystem(token=Path("~/.hf_token_main").expanduser().read_text().strip())
R = "datasets/katsukiono/parc2026-box/runs/pod1120"
for sub in [""] + sys.argv[1:]:
    for x in sorted(fs.ls(f"{R}/{sub}".rstrip("/"), detail=True), key=lambda x: x["name"]):
        lc = x.get("last_commit"); t = getattr(lc, "date", None) if lc else None
        print(" ", x["name"].split("pod1120/")[-1], x["type"], x.get("size"), t)
print("HF_LS_DONE")

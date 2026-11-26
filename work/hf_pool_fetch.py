#!/usr/bin/env python3
"""11/02 HF(katsukiono/parc2026-box)に上げた手本のプールを box の置き場へ取る(Mac で作ったラメキンの手本など)。
取った後に HF と手元の本数を照合する。トークンは ~/hf_token_main.txt(表示しない)。
usage: python hf_pool_fetch.py <リポの中のパス 例 t12pools/pool_ramekin_i0> <置き場 例 ~/data/parc/r3gen/ramekin_i0>
"""
import os
import shutil
import sys

from huggingface_hub import HfApi, snapshot_download

REPO = os.environ.get("REPO", "katsukiono/parc2026-box")
src, dst = sys.argv[1].strip("/"), os.path.expanduser(sys.argv[2])
tok = open(os.path.expanduser("~/hf_token_main.txt")).read().strip()
api = HfApi(token=tok)
hf = {f.path.split("/")[-1] for f in api.list_repo_tree(REPO, path_in_repo=src, repo_type="dataset") if f.path.endswith(".npz")}
os.makedirs(dst, exist_ok=True)
have = {f for f in os.listdir(dst) if f.endswith(".npz")}
if hf - have:
    tmp = "/work/_dl_pool"
    p = snapshot_download(REPO, repo_type="dataset", token=tok, allow_patterns=[src + "/*.npz"], local_dir=tmp, max_workers=16)
    for f in os.listdir(os.path.join(p, src)):
        if f.endswith(".npz") and f not in have:
            shutil.move(os.path.join(p, src, f), os.path.join(dst, f))
loc = {f for f in os.listdir(dst) if f.endswith(".npz")}
print(f"{src} → {dst}: HF {len(hf)} / 手元 {len(loc)} {'OK' if hf <= loc else '★ 欠け'}")

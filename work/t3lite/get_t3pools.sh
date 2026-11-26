#!/bin/bash
# ★ 11/03 t3lite(T3 の小さいモデル)を Mac で: box で作った T3 の手本のうち HF katsukiono t3pools/ にあって Mac に無いものを取る(約 1.45GB)。
set -uo pipefail
cd ~/dev/PARC2026_pre
HF_TOKEN=$(tr -d '\n' < ~/.hf_token_main) ./venv/bin/python - <<'PY'
import os, shutil
from huggingface_hub import snapshot_download
want = ["pool_t3g1101_d6a", "pool_t3g1101_d6b", "pool_t3g1101_d8a", "pool_t3g1101_d8b", "pool_t3g1101_dz1a", "pool_t3g1101_dz1b", "pool_t3g1101_dz2a", "pool_t3g1101_dz2b"]
dst = "work/t3lite/t3pools_hf"; tmp = dst + "/_dl"
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[f"t3pools/{n}/*.npz" for n in want], local_dir=tmp, max_workers=8)
for n in want:
    os.makedirs(f"{dst}/{n}", exist_ok=True)
    for f in os.listdir(f"{tmp}/t3pools/{n}"):
        shutil.move(f"{tmp}/t3pools/{n}/{f}", f"{dst}/{n}/{f}")
    print(n, len([f for f in os.listdir(f"{dst}/{n}") if f.endswith(".npz")]))
shutil.rmtree(tmp, ignore_errors=True)
print("GET_T3POOLS_DONE")
PY

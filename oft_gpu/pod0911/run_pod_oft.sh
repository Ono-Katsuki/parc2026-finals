#!/bin/bash
# 09/11: HF から OFT 学習データを取り込み、rp_t3_oft.sh(f5rep 27000 起点)を回す。
set -uo pipefail
cd /workspace/w2
log() { echo "$(date '+%m/%d %H:%M') $*"; }
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
apt-get update -qq > /tmp/aptu.log 2>&1; apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 libmagickwand-dev > /tmp/apt.log 2>&1; log "apt rc=$?"
log "1) HF から data_t3oft_synth を取得"
/workspace/w2/venv_parc/bin/python - <<'PY'
import os, shutil
from huggingface_hub import snapshot_download
d = snapshot_download("katsukiono/parc2026-box", repo_type="dataset", allow_patterns=["pools/data_t3oft_synth/*"], local_dir="/workspace/w2/dl_synth")
src = "/workspace/w2/dl_synth/pools/data_t3oft_synth"; dst = "/workspace/w2/pools/data_t3oft_synth"
os.makedirs(dst, exist_ok=True)
n = 0
for f in os.listdir(src):
    shutil.move(os.path.join(src, f), os.path.join(dst, f)); n += 1
print("fetched", n, "files →", dst)
PY
log "  $(ls /workspace/w2/pools/data_t3oft_synth/*.npz | wc -l) npz / $(du -sh /workspace/w2/pools/data_t3oft_synth | cut -f1)"
log "2) OFT 学習(LEG=t3synth, STEPS=21000)"
ROOT=/workspace/w2 KIT=/workspace/w2/kit LP=/workspace/w2/LIBERO-plus FIN=/workspace/w2/finrepo VENV=/workspace/w2/venv_parc \
  LEG=t3synth DATA=/workspace/w2/pools/data_t3oft_synth STEPS=21000 SAVE_EVERY=7000 EVAL_STEPS="7000 14000 21000" \
  bash /workspace/w2/rp_t3_oft.sh > /workspace/w2/state/logs/t3synth_oft.log 2>&1
log "OFT rc=$?"
log "POD_OFT_DONE"

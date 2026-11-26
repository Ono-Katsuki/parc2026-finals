#!/bin/bash
# 2026-09-11 新 Pod(A100 80GB、cu130 image)の最小構成: LIBERO-plus(コード+アセット、HF)→ rp_fastsetup.sh(kit/finrepo/oft_model/venv_parc)
#   → f5rep ckpt_27000 取得 → 焼き込み model_f5rep27000 → NEWPOD_READY
#   使い方: nohup bash /workspace/w2/rp_newpod.sh > /workspace/w2/newpod.log 2>&1 &
set -uo pipefail
W2=/workspace/w2; LP=$W2/LIBERO-plus; VB=/workspace/vb; KIT=$W2/kit
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$W2/logs" "$W2/state/logs" "$W2/state/results" "$W2/pools" /workspace/dl
[ -n "$HF_TOKEN" ] || { log "★ HF_TOKEN が環境に無い"; exit 1; }
log "0) apt / uv / venv_boot"
apt-get update -qq > /dev/null 2>&1
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 zstd curl bc unzip libmagickwand-dev > "$W2/logs/apt.log" 2>&1 || log "(apt 一部失敗)"
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
command -v uv >/dev/null || pip install -q uv > /dev/null 2>&1 || true
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q huggingface_hub; }
fetch() {  # fetch <repo内パス> <展開先>
  local rel=$1 dst=$2 f
  f=$("$VB/bin/python" - "$rel" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("katsukiono/parc2026-box", sys.argv[1], repo_type="dataset", local_dir="/workspace/dl"))
EOF
) || return 1
  mkdir -p "$dst"; tar --zstd --no-same-owner -xf "$f" -C "$dst" || return 1; rm -f "$f"
}
log "1) LIBERO-plus コード + アセット"
if [ ! -f "$LP/libero/libero/__init__.py" ]; then
  mkdir -p "$LP"; fetch code/libero_code.tar.zst "$LP" || { log "★ libero_code 取得失敗"; exit 1; }
  [ -f "$LP/libero/libero/__init__.py" ] || { sub=$(ls -d "$LP"/*/ | head -1); mv "$sub"* "$LP"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
  [ -f "$LP/libero/libero/__init__.py" ] || { log "★ LIBERO-plus の展開先が違う"; ls "$LP"; exit 1; }
fi
n_tex=$(ls "$LP/libero/libero/assets/textures" 2>/dev/null | wc -l)
if [ "$n_tex" -lt 50 ]; then
  fetch assets/libero_assets.tar.zst "$LP/libero/libero" || { log "★ アセット取得失敗"; exit 1; }
fi
log "   textures $(ls "$LP/libero/libero/assets/textures" | wc -l) / assets $(du -sBG "$LP/libero/libero/assets" | cut -f1)"
log "2) rp_fastsetup.sh(kit/finrepo/config/oft_model/venv_parc)"
W2=$W2 LP=$LP bash "$W2/rp_fastsetup.sh" > "$W2/logs/fastsetup.log" 2>&1
grep -q FASTSETUP_DONE "$W2/logs/fastsetup.log" || { log "★ fastsetup 失敗"; tail -15 "$W2/logs/fastsetup.log"; exit 1; }
tail -3 "$W2/logs/fastsetup.log"
ln -sfn "$W2/oft_model" "$W2/oft_model" 2>/dev/null
log "3) f5rep ckpt_27000 取得"
d=$W2/runs/f5rep_s0/ckpt_27000; mkdir -p "$d"
"$VB/bin/python" - "$d" <<'EOF' || exit 1
import os, sys
from huggingface_hub import HfApi, hf_hub_download
d = sys.argv[1]; rid = "katsukiono/parc2026-box"; api = HfApi(); pre = "runs/f5rep/ckpt_27000/"
files = [f for f in api.list_repo_files(rid, repo_type="dataset") if f.startswith(pre)]
assert files, "★ HF に f5rep/ckpt_27000 が無い"
for f in files:
    p = hf_hub_download(rid, f, repo_type="dataset", local_dir="/workspace/dl")
    os.replace(p, os.path.join(d, os.path.basename(f).replace("__", "--")))
print("  fetched", len(files), "→", d)
EOF
log "4) 焼き込み model_f5rep27000"
PY=$W2/venv_parc/bin/python
"$PY" "$KIT/oft_gpu/soup_from_adapters_gpu.py" --base "$W2/oft_model" --a "$d" --b "$d" --vendor "$KIT/finals_sub/vendor" --out "$W2/model_f5rep27000" > "$W2/logs/bake_f5rep27000.log" 2>&1 || { log "★ 焼き込み失敗"; tail -8 "$W2/logs/bake_f5rep27000.log"; exit 1; }
"$PY" - "$W2/model_f5rep27000/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; cfg = json.load(open(p)); v = str(cfg.get("_name_or_path", ""))
if v.startswith("/") or "workspace" in v: cfg["_name_or_path"] = "openvla-oft"; json.dump(cfg, open(p, "w"), indent=2)
EOF
ls "$W2/model_f5rep27000"/*_checkpoint.pt > /dev/null || { log "★ checkpoint.pt が無い"; exit 1; }
log "NEWPOD_READY (du $(du -sBG /workspace | cut -f1))"

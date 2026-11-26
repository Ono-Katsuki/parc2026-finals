#!/bin/bash
# 10/31 π の準備だけ(r3_pi.sh の学習レーンの準備と同じ: π 同梱物・venv_pi の確認・ベースの重み・トークナイザ)。
# 穴埋めの π 試行(r3_pi_bon.py)を r3t2m の学習より先に回すため。印 p00_r3_prep は付けない(学習レーンが確かめ直す)
set -uo pipefail
export ROOT=/work; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; W=$ROOT/pi; P=$HOME/data/parc
VENV=$HOME/venv_pi; VB=$W/vb
mkdir -p "$W" "$ROOT/hf"
export HF_HUB_CACHE=$ROOT/hf HF_HOME=$ROOT/hf
tok() { cat "$P/$1" 2>/dev/null; }
( flock -w 600 9; "$VB/bin/python" -c "import huggingface_hub, zstandard" 2>/dev/null \
  || { python3 -m venv "$VB" && "$VB/bin/pip" install -q --upgrade pip huggingface_hub zstandard; } ) 9>"$W/.vb.lock"
link_tokenizer() {
  local t=models--google--paligemma-3b-pt-224 s
  for s in "$KIT/finals_pi/model_weights/hf_cache/$t" "$KIT/finals_pi/model_weights/hf_cache/hub/$t"; do
    [ -d "$s/snapshots" ] && { [ -e "$ROOT/hf/$t" ] || ln -sfn "$s" "$ROOT/hf/$t"; return 0; }
  done
  return 1
}
fetch_tar() {
  local f
  f=$(HF_TOKEN=$(tok .hf_token) "$VB/bin/python" - "$1" "$2" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", local_dir=os.environ.get("ROOT", "/work") + "/dl"))
PY
) || return 1
  mkdir -p "$3"; tar --zstd --no-same-owner -xf "$f" -C "$3" || return 1; rm -f "$f"
}
POL=$KIT/finals_pi/model_weights/policy
if [ ! -f "$POL/config.json" ] || [ ! -f "$KIT/finals_pi/policy_server.py" ] || [ ! -f "$KIT/work/pool_labels.csv" ]; then
  echo "π 同梱物"; ROOT=$ROOT fetch_tar katsukiono/parc2026-box pi_pod/pi_box_kit.tar.zst "$KIT" || { echo "★ π 同梱物の取得失敗"; exit 1; }
fi
[ -f "$VENV/pi_ok" ] || { echo "★ venv_pi が無い(r3_pi.sh の準備で作る)"; exit 1; }
if [ ! -f "$POL/model.safetensors" ]; then
  echo "重み lerobot/pi05_libero_finetuned_v044"
  ROOT=$ROOT "$VB/bin/python" - "$POL" <<'PY' || exit 1
import sys, os, shutil
from huggingface_hub import hf_hub_download
f = hf_hub_download("lerobot/pi05_libero_finetuned_v044", "model.safetensors", local_dir=os.environ.get("ROOT", "/work") + "/dl/v044")
shutil.move(f, sys.argv[1] + "/model.safetensors"); print("  model.safetensors →", sys.argv[1])
PY
fi
link_tokenizer || { echo "★ トークナイザが同梱物に無い"; exit 1; }
# r3t1m 96k(T1 の暗記 π)も試す方策に: HF HF_MODELS_USER から
CK=/work/pi/runs/pi_r3t1m/ckpt_96000
if [ ! -f "$CK/model.safetensors" ]; then
  echo "r3t1m 96k を HF から"
  HF_TOKEN=$(tok .hf_token_models) "$VB/bin/python" - "$CK" <<'PY' || exit 1
import sys, os
from huggingface_hub import snapshot_download
p = snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=["pi/r3/r3t1m/ckpt_96000/*"], local_dir="/work/dl/r3t1m", max_workers=8)
os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
os.symlink(p + "/pi/r3/r3t1m/ckpt_96000", sys.argv[1]); print("  →", sys.argv[1])
PY
fi
ls -la "$POL/model.safetensors" "$CK/model.safetensors" | cut -c1-150
echo PI_PREP_DONE

#!/bin/bash
# 2026-09-12: π0.5 の T3 継続学習(レグ)を Runpod(A40/A6000/L40S 48GB、cu130 image)で回すための構築。
#   Mac と同じ配置を /workspace/pi の下に作り、$HOME/dev/{PARC2026_pre,LIBERO-plus,PARC2026_final} を symlink で揃える
#   → Mac 用の work/chain_pi_t3_legs.sh / run_pi_legs.sh がほぼそのまま動く(venv は ./venv → venv_pi)。
#   入力(HF katsukiono/parc2026-box): pi_pod/pi_pod_kit.tar.zst(リポジトリ+finals_pi+評価資産) / pi_pod_data.tar.zst(pool_t3_synth, pool_human_replay)
#          / pi_pod_extra.tar.zst(work/repack の vendor lerobot) / code/libero_code.tar.zst / assets/libero_assets.tar.zst / code/finrepo.tar.zst
#          / runs/pi_legs/<START_TAG>/checkpoint(起点の重み。START_TAG 既定 bal_leg1)
#   使い方: nohup bash /workspace/pi/rp_pi_pod.sh > /workspace/pi/setup.log 2>&1 &   → PI_POD_READY
set -uo pipefail
W=/workspace/pi; VENV=$W/venv_pi; PY=$VENV/bin/python; VB=/workspace/vb
START_TAG=${START_TAG:-bal_leg1}
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$W" /workspace/dl "$HOME/dev"
[ -n "$HF_TOKEN" ] || { log "★ HF_TOKEN が無い"; exit 1; }

log "0) apt / EGL / uv / venv_boot"
apt-get update -qq > /dev/null 2>&1
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 zstd curl unzip zip zsh > "$W/apt.log" 2>&1 || log "(apt 一部失敗)"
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

log "1) リポジトリ(kit)・データ・vendor"
R=$W/PARC2026_pre
[ -f "$R/work/train_sft_pi05_fast.py" ] || { mkdir -p "$R"; fetch pi_pod/pi_pod_kit.tar.zst "$R" || exit 1; }
[ -d "$R/work/pool_t3_synth" ] || fetch pi_pod/pi_pod_data.tar.zst "$R" || exit 1
[ -d "$R/work/repack/vendor/lerobot" ] || fetch pi_pod/pi_pod_extra.tar.zst "$R" || exit 1
ln -sfn "$R" "$HOME/dev/PARC2026_pre"
log "   $(ls $R/work/pool_t3_synth/*.npz | wc -l) 逆転タスク / $(ls $R/work/pool_human_replay/*.npz | wc -l) 順方向タスク"

log "2) LIBERO-plus(コード+アセット)と finrepo"
LP=$W/LIBERO-plus
if [ ! -f "$LP/libero/libero/__init__.py" ]; then
  mkdir -p "$LP"; fetch code/libero_code.tar.zst "$LP" || exit 1
  [ -f "$LP/libero/libero/__init__.py" ] || { sub=$(ls -d "$LP"/*/ | head -1); mv "$sub"* "$LP"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
fi
[ "$(ls "$LP/libero/libero/assets/textures" 2>/dev/null | wc -l)" -ge 50 ] || fetch assets/libero_assets.tar.zst "$LP/libero/libero" || exit 1
ln -sfn "$LP" "$HOME/dev/LIBERO-plus"
FIN=$W/PARC2026_final
if [ ! -d "$FIN/compe/t3" ]; then
  mkdir -p "$FIN"; fetch code/finrepo.tar.zst "$FIN" || exit 1
  [ -d "$FIN/compe/t3" ] || { sub=$(ls -d "$FIN"/*/ | head -1); mv "$sub"* "$FIN"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
fi
ln -sfn "$FIN" "$HOME/dev/PARC2026_final"
mkdir -p ~/.libero; L=$LP/libero/libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n" $L $L $L $L $L > ~/.libero/config.yaml

log "3) venv_pi(torch cu130 + finals_pi requirements + sim)"
if [ ! -f "$VENV/pi_ok" ]; then
  if [ ! -x "$PY" ]; then
    if command -v uv >/dev/null; then uv venv --python 3.10 --seed "$VENV"; elif command -v python3.10 >/dev/null; then python3.10 -m venv "$VENV"; else python3 -m venv "$VENV"; fi
  fi
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
  grep -viE "^(torch|torchvision)" "$R/finals_pi/requirements.txt" > "$W/req_pi.txt"
  "$VENV/bin/pip" install -q -r "$W/req_pi.txt" || { log "★ finals_pi requirements 失敗"; exit 1; }
  "$VENV/bin/pip" install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" bddl==3.6.0 scikit-image scipy matplotlib easydict "imageio[ffmpeg]" thop future hydra-core cloudpickle usd-core Wand requests || { log "★ sim 依存失敗"; exit 1; }
  "$VENV/bin/pip" install -q -e "$LP" 2>/dev/null || log "(libero editable install 失敗 → PYTHONPATH で使う)"
  "$VENV/bin/pip" install -q "opencv-python-headless==4.11.0.86"   # numpy 1.26 と組む版(4.12 は numpy>=2 を要求)
  PYTHONPATH="$LP:$R" "$PY" - <<'EOF' || exit 1
import torch, transformers, mujoco, robosuite, numpy, msgpack, fastapi
assert torch.cuda.is_available(), "★ CUDA が見えない"
print("  torch", torch.__version__, torch.cuda.get_device_name(0), "| transformers", transformers.__version__, "| numpy", numpy.__version__, "| mujoco", mujoco.__version__)
import libero
EOF
  touch "$VENV/pi_ok"
fi
ln -sfn "$VENV" "$R/venv"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$PY" - <<'EOF' || log "★ EGL 描画失敗"
import mujoco, time
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 1'/><body><geom size='.1'/></body></worldbody></mujoco>")
d = mujoco.MjData(m); r = mujoco.Renderer(m, 128, 128); t0 = time.time()
for _ in range(50): mujoco.mj_step(m, d); r.update_scene(d); r.render()
print(f"  EGL 描画 {50/(time.time()-t0):.0f} fps"); r.close()
EOF

log "4) 起点の重み runs/pi_legs/$START_TAG/checkpoint"
CK=$R/work/sft_t3_$START_TAG/checkpoint
if [ ! -f "$CK/model.safetensors" ]; then
  mkdir -p "$CK"
  "$VB/bin/python" - "$START_TAG" "$CK" <<'EOF' || exit 1
import sys, os, shutil
from huggingface_hub import snapshot_download
tag, ck = sys.argv[1], sys.argv[2]
p = snapshot_download("katsukiono/parc2026-box", repo_type="dataset", allow_patterns=[f"runs/pi_legs/{tag}/checkpoint/*"], local_dir="/workspace/dl")
src = os.path.join(p, "runs/pi_legs", tag, "checkpoint")
for f in os.listdir(src): shutil.move(os.path.join(src, f), os.path.join(ck, f))
print("  fetched", os.listdir(ck))
EOF
fi
# Mac 用チェーンの Pod 版: 描画は EGL、学習は cuda
sed -e 's/MUJOCO_GL=glfw/MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0/' -e 's#df -g / | tail -1 | awk "{print \\$4}"#df -BG / | tail -1 | awk "{print \\$4}" | tr -d G#' "$R/work/chain_pi_t3_legs.sh" > "$R/work/chain_pi_t3_legs_pod.sh"
grep -q "MUJOCO_GL=egl" "$R/work/chain_pi_t3_legs_pod.sh" || { log "★ チェーンの sed 失敗"; exit 1; }
log "PI_POD_READY start=$START_TAG (du $(du -sBG /workspace | cut -f1))"

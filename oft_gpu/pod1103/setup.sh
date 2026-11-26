#!/bin/bash
# ★ 11/03 Runpod Pod(A100 80GB)を box と同じ配置にする(ユーザーの指示)。記録 records/2026-10-30/r3x.md の 11/03 夜。
#   box 用の台本(dag_t2_roll.sh・dag_tchr.sh・dag_fill_chain.sh・r3_smooth_sel.sh・make_mix.py・r3_pi.sh)を書き換えずに動かすため:
#     /work → /workspace/work、~/data → /workspace/data(P = ~/data/parc)、~/r3x → /work/kit/oft_gpu、~/venv_pi と ~/venv_parc → 同じ venv
#   入力(HF katsukiono/parc2026-box): code/pod1103/kit_pod1103.tar.zst(Mac の現行コード+先生のデータ+evalcfg)・code/pod1103/libero_code_mac1103.tar.zst
#     (Mac の LIBERO-plus、env_wrapper の手直し・libero_90x・newobj/mix の init 込み)・assets/libero_assets.tar.zst
#   トークンは先に SSH で $P/.hf_token_main(katsukiono)・$P/.hf_token_models(HF_MODELS_USER)に置く(値はここに書かない)。
#   usage: setsid nohup bash /workspace/setup.sh > /workspace/setup.log 2>&1 < /dev/null &   → POD1103_READY
set -uo pipefail
log() { echo "$(date -u '+%m/%d %H:%M:%S') setup: $*"; }
WS=/workspace; VB=$WS/vb; VENV=$WS/venv_pi; PY=$VENV/bin/python
mkdir -p $WS/work $WS/data/parc/r3gen $WS/dl
[ -L /work ] || { [ -d /work ] && rmdir /work 2>/dev/null; ln -sfn $WS/work /work; }
[ -L $HOME/data ] || ln -sfn $WS/data $HOME/data
P=$HOME/data/parc
for t in .hf_token_main .hf_token_models; do [ -s $P/$t ] || { log "★ $P/$t が無い(SSH で置く)"; exit 1; }; done
cp $P/.hf_token_main $P/.hf_token; chmod 600 $P/.hf_token*

log "0) apt / EGL"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > /dev/null 2>&1
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 zstd curl unzip zip zsh bc rsync libmagickwand-dev > $WS/apt.log 2>&1 || log "(apt 一部失敗 → $WS/apt.log)"
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
ldconfig -p | grep -q libEGL_nvidia || log "★ libEGL_nvidia が無い(描画が通らなければ ドライバ .run から入れる: parc2026-runpod-pod-1007)"
command -v uv > /dev/null || pip install -q uv > /dev/null 2>&1 || true
[ -x $VB/bin/python ] || { python3 -m venv $VB && $VB/bin/pip install -q huggingface_hub hf_transfer; }
fetch() {  # fetch <repo 内パス> <展開先>
  local f
  f=$(HF_HUB_ENABLE_HF_TRANSFER=1 HF_TOKEN=$(cat $P/.hf_token_main) $VB/bin/python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', sys.argv[1], repo_type='dataset', local_dir='$WS/dl'))" "$1") || return 1
  mkdir -p "$2" && tar --zstd --no-same-owner -xf "$f" -C "$2" && rm -f "$f"
}

log "1) kit → /work/kit"
K=/work/kit
[ -f $K/.pod1103_ok ] || { rm -rf $K; fetch code/pod1103/kit_pod1103.tar.zst $K && touch $K/.pod1103_ok || { log "★ kit"; exit 1; }; }
ln -sfn $K/oft_gpu $HOME/r3x
mkdir -p $HOME/dev; ln -sfn $K $HOME/dev/PARC2026_pre

log "2) LIBERO-plus(Mac のコード + アセット)"
LP=/work/LIBERO-plus
[ -f $LP/.pod1103_ok ] || { rm -rf $LP; fetch code/pod1103/libero_code_mac1103.tar.zst $LP && touch $LP/.pod1103_ok || { log "★ libero code"; exit 1; }; }
[ "$(ls $LP/libero/libero/assets/scenes 2>/dev/null | wc -l)" -ge 263 ] || { rm -rf $LP/libero/libero/assets; fetch assets/libero_assets.tar.zst $LP/libero/libero || { log "★ assets"; exit 1; }; }
log "   scenes $(ls $LP/libero/libero/assets/scenes | wc -l)・newobj init $(ls $LP/libero/libero/init_files/libero_newobj | wc -l)"
ln -sfn $LP $HOME/dev/LIBERO-plus
mkdir -p ~/.libero; L=$LP/libero/libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n" $L $L $L $L $L > ~/.libero/config.yaml

log "3) venv(torch cu130 + finals_pi + sim)。venv_pi・venv_parc は同じもの"
if [ ! -f $VENV/pod_ok ]; then
  [ -x $PY ] || { if command -v uv > /dev/null; then uv venv --python 3.10 --seed $VENV; else python3 -m venv $VENV; fi; }
  $VENV/bin/pip install -q --upgrade pip
  $VENV/bin/pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || { log "★ torch"; exit 1; }
  grep -viE "^(torch|torchvision)" $K/finals_pi/requirements.txt > $WS/req_pi.txt
  $VENV/bin/pip install -q -r $WS/req_pi.txt || { log "★ finals_pi requirements"; exit 1; }
  $VENV/bin/pip install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" bddl==3.6.0 scikit-image scipy matplotlib easydict \
      "imageio[ffmpeg]" thop future hydra-core cloudpickle usd-core Wand requests huggingface_hub hf_transfer zstandard || { log "★ sim 依存"; exit 1; }
  $VENV/bin/pip install -q "opencv-python-headless==4.11.0.86"
  $VENV/bin/pip install -q -e $LP > /dev/null 2>&1 || log "(libero editable 失敗 → PYTHONPATH で使う)"
  PYTHONPATH=$LP:$K $PY -c "
import torch, transformers, mujoco, robosuite, numpy, msgpack, fastapi, wand.image
assert torch.cuda.is_available(), 'CUDA が見えない'
print('  torch', torch.__version__, torch.cuda.get_device_name(0), '| transformers', transformers.__version__, '| numpy', numpy.__version__, '| mujoco', mujoco.__version__)
import libero" || { log "★ venv の検査"; exit 1; }
  touch $VENV/pod_ok
fi
ln -sfn $VENV $HOME/venv_pi; ln -sfn $VENV $HOME/venv_parc; ln -sfn $VENV $K/venv
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl $PY - <<'EOF' || { log "★ EGL 描画失敗"; exit 1; }
import mujoco, time
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 1'/><body><geom size='.1'/></body></worldbody></mujoco>")
d = mujoco.MjData(m); r = mujoco.Renderer(m, 128, 128); t0 = time.time()
for _ in range(50): mujoco.mj_step(m, d); r.update_scene(d); r.render()
print(f"  EGL 描画 {50/(time.time()-t0):.0f} fps"); r.close()
EOF
nproc; free -g | head -2; df -BG $WS | tail -1; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
log "POD1103_READY"

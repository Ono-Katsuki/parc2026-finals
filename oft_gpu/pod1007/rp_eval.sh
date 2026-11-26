#!/bin/bash
# 10/07 Pod の評価レーン(ユーザーの指示= t2colB と t1r)。学習と同じ Pod で並べて回す。
#   同じ機械で R1 も測る(機械が違うと 1 本ごとの結果は一致しない)。順番: r2tsel2 18k の t2colB → R1 の t2colB → r2t1sel 18k の t1r → R1 の t1r
#   → (時間があれば)r2tsel2 18k の t1r。各 4 エピソード・seed 200〜、box の t12_eval と同じ収集器(collect_dpo.py)と server(oft_server_ab.py)。
#   シミュレータの venv は学習と別(venv_eval、box_setup.sh)。結果は katsukiono results/pod1007/ に。終了印 EVAL_DONE(run_eval.log)
set -uo pipefail
W=/workspace/w; ROOT=$W; KIT=$W/kit; LP=$W/LIBERO-plus; VB=/workspace/vb; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor
VE=$W/venv_eval; PY=$VE/bin/python; PYT=$W/venv/bin/python; E=$W/eval; P=$W/parc
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root}
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$E" "$P" "$W/logs"
dl() { HF_TOKEN=$(cat "$TOK/main") "$VB/bin/python" - "$@"; }
fetch() {  # fetch <katsukiono 内のパス> <展開先>
  local f; f=$(dl "$1" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("katsukiono/parc2026-box", sys.argv[1], repo_type="dataset", local_dir="/workspace/dl", token=os.environ["HF_TOKEN"]))
PY
) || return 1
  mkdir -p "$2" && tar --zstd --no-same-owner -xf "$f" -C "$2" 2>>"$W/logs/untar.log"; local rc=$?; rm -f "$f"; return $rc
}

log "e1) apt・EGL・LIBERO-plus(コード + アセット)"
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 libmagickwand-dev curl > "$W/logs/apt_eval.log" 2>&1 || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 libmagickwand-dev curl >> "$W/logs/apt_eval.log" 2>&1; }
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
# ★ この community のホストは NVIDIA_DRIVER_CAPABILITIES=all にしても描画用の libEGL_nvidia を渡さない(EGL のデバイス 0 個)。
#   ホストのドライバと同じ版(595.91.07)の配布物から取り出した 6 本(/workspace/nvgl/lib)を入れる。コンテナ層は起動し直すと消えるので毎回
if ! ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1 && [ -d /workspace/nvgl/lib ]; then
  cp /workspace/nvgl/lib/* /usr/lib/x86_64-linux-gnu/ && ln -sf libEGL_nvidia.so.595.91.07 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 && ldconfig
fi
[ -f "$LP/libero/libero/__init__.py" ] || fetch code/libero_code.tar.zst "$LP" || { log "★ LIBERO コード失敗"; exit 1; }
[ -d "$LP/libero/libero/assets/textures" ] || fetch assets/libero_assets.tar.zst "$LP/libero/libero" || { log "★ アセット失敗"; exit 1; }
log "  アセット $(du -sh $LP/libero/libero/assets | cut -f1)"
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<CFG
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFG

log "e2) venv_eval(box_setup.sh)"
if [ ! -f "$VE/ok" ]; then
  command -v uv >/dev/null || pip install -q uv >/dev/null 2>&1
  [ -x "$PY" ] || uv venv --python 3.10 --seed "$VE" > /dev/null || exit 1
  VENV="$VE" ROOT="$ROOT" HF_PAYLOAD=katsukiono/parc2026-box bash "$KIT/oft_gpu/box_setup.sh" > "$W/logs/box_setup_eval.log" 2>&1 || { log "★ box_setup 失敗"; tail -8 "$W/logs/box_setup_eval.log"; exit 1; }
  "$VE/bin/pip" install -q msgpack requests Wand || exit 1
  "$VE/bin/pip" install -q tokenizers==0.19.1 huggingface_hub==0.23.0 "timm==0.9.16" || exit 1
  touch "$VE/ok"
fi
grep -E "描画|fps" "$W/logs/box_setup_eval.log" | tail -2

bake() {  # bake <名前> <アダプタ dir>(R1 の上に焼く = box の ckpt:<leg>:<step> と同じ)
  local m=$W/model_$1
  [ -f "$m/.complete" ] && return 0
  rm -rf "$m"; log "  焼く $1"
  "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$2" --b "$2" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_$1.log" 2>&1 \
    && touch "$m/.complete" || { log "★ $1 の焼き失敗"; tail -3 "$W/logs/bake_$1.log"; return 1; }
}
t12() {  # t12 <名前> <モデル dir> <物差し> [並列]
  local name=$1 model=$2 tf=$KIT/work/evalcfg/$3 par=${4:-2} k nt out=$E/eval_$1
  [ -f "$out/DONE" ] && { log "  $name は済み"; return 0; }
  nt=$(grep -c . "$tf"); mkdir -p "$out" "$W/shard"; rm -f "$W/shard/${name}_"*
  awk -v n="$par" -v d="$W/shard/${name}_" 'NF { print > (d (c++ % n) ".txt") }' "$tf"
  log "  評価 $name: $3 $nt タスク × 4、$par 本"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PARC_LIBERO="$LP"
  local SRVS=() CP=()
  for k in $(seq 0 $((par - 1))); do
    PARC_OFT_MODEL="$model" PYTHONPATH="$VENDOR:$KIT/oft" "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port $((8200 + k)) > "$W/logs/srv_${name}_$k.log" 2>&1 & SRVS[$k]=$!
  done
  for k in $(seq 0 $((par - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8200 + k))/" && break; kill -0 ${SRVS[$k]} 2>/dev/null || { log "★ server 落ち"; tail -5 "$W/logs/srv_${name}_$k.log"; kill "${SRVS[@]}" 2>/dev/null; return 1; }; sleep 5; done
  done
  for k in $(seq 0 $((par - 1))); do
    PYTHONPATH="$LP:$KIT" PARC_POLICY_URL="http://127.0.0.1:$((8200 + k))" PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
      PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$W/shard/${name}_$k.txt" PARC_OUT="$out" PARC_MODEL_PATH="$model" \
      PARC_T1_TASKS_CSV="$W/shard/t1csv_${name}_$k.csv" "$PY" "$KIT/work/collect_dpo.py" 4 "$(grep -c . "$W/shard/${name}_$k.txt")" > "$W/logs/eval_${name}_$k.log" 2>&1 & CP[$k]=$!
  done
  wait "${CP[@]}"; kill "${SRVS[@]}" 2>/dev/null; wait "${SRVS[@]}" 2>/dev/null
  "$PY" - "$out" "$nt" <<'PY' | tee "$out/SUMMARY.txt"
import sys, json, glob, numpy as np
s = c = t = n = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    for ep in json.loads(str(np.load(f, allow_pickle=True)["meta"])).get("episodes", []):
        n += 1; d = bool(ep.get("success")); col = bool(ep.get("collided"))
        s += d and not col; c += d and col; t += (not d)
print(f"  成功 {s} / 衝突 {c} / 未達 {t} / エピソード {n}(期待 {int(sys.argv[2]) * 4})")
PY
  touch "$out/DONE"
}

log "e3) r2tsel2 18k の t2colB(学習済みを待つ)"
until [ -f "$W/runs/r2tsel2_s0/ckpt_18000/adapter_model.safetensors" ]; do sleep 60; done; sleep 60
bake r2tsel2_18k "$W/runs/r2tsel2_s0/ckpt_18000" && t12 r2tsel2_18k_t2colB "$W/model_r2tsel2_18k" t2colB_tasks.txt 2
log "e4) R1 の t2colB"; t12 r1_t2colB "$W/model_r1base" t2colB_tasks.txt 2
log "e5) r2t1sel 18k の t1r(学習済みを待つ)"
until [ -f "$W/runs/r2t1sel_s0/ckpt_18000/adapter_model.safetensors" ] || ! pgrep -f rp_r2ext.sh >/dev/null; do sleep 60; done; sleep 60
[ -f "$W/runs/r2t1sel_s0/ckpt_18000/adapter_model.safetensors" ] && bake r2t1sel_18k "$W/runs/r2t1sel_s0/ckpt_18000" && t12 r2t1sel_18k_t1r "$W/model_r2t1sel_18k" t1_ruler_tasks.txt 2
log "e6) R1 の t1r"; t12 r1_t1r "$W/model_r1base" t1_ruler_tasks.txt 2
log "e7) r2tsel2 18k の t1r"; t12 r2tsel2_18k_t1r "$W/model_r2tsel2_18k" t1_ruler_tasks.txt 2

log "e8) 結果を HF へ(katsukiono results/pod1007/)"
HF_TOKEN=$(cat $TOK/main) "$VB/bin/python" - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="/workspace/w/eval", path_in_repo="results/pod1007", repo_id="katsukiono/parc2026-box",
    repo_type="dataset", commit_message="pod 10/07 eval t2colB/t1r")
print("  上げた")
PY
log "EVAL_DONE"

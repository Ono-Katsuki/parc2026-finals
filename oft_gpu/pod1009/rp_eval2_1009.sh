#!/bin/bash
# 10/09 昼 評価レーンの追加(ユーザーの指示)。
#   rp_eval_1009.sh(R1 / r2t1sel / w0.5 / w0.3)の t2b が終わったら走る(w0.7 は止める)。前半(e0〜e3)は同じもの(済みなら素通り)。
#   候補: s1318 = RIS だけのレッグ r2t1sel の 13.5k と 18k の重み平均(同じレッグの ckpt soup、ckpt の揺れを均す)
#         sx    = R1 + ½Δr2t1sel + ½Δr2tsel2(両方とも t2colB で +16〜+24、t2 の揺れは別向き → 平均で揺れだけ消えるか)
#   物差しは判別力の高い t2colB → t2 → t2b。R1 は rp_eval_1009.sh の r1_* を対応に使う(同じ Pod・同じ seed)。
#     setsid nohup bash /workspace/w/kit/oft_gpu/pod1009/rp_eval2_1009.sh > /workspace/w/run_eval2.log 2>&1 < /dev/null &
set -uo pipefail
W=/workspace/w; ROOT=$W; KIT=$W/kit; LP=$W/LIBERO-plus; VB=/workspace/vb; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor
VE=$W/venv_eval; PY=$VE/bin/python; PYT=$W/venv/bin/python; E=$W/eval
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$E" "$W/logs" /workspace/dl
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

log "e0) 学習レーンの kit・venv を待つ"
until [ -f "$KIT/oft_gpu/merge_alpha.py" ] && [ -f "$W/venv/ok" ]; do sleep 30; done

log "e1) apt・EGL・LIBERO-plus(コード + アセット)"
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 libmagickwand-dev curl > "$W/logs/apt_eval.log" 2>&1 || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 libmagickwand-dev curl >> "$W/logs/apt_eval.log" 2>&1; }
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if ! ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1; then
  # ★ 10/07: community のホストは描画用の libEGL_nvidia を渡さない(EGL のデバイス 0 個)→ ホストのドライバと同じ版の配布物から 6 本を取り出す
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
  log "  libEGL_nvidia が無い → ドライバ $V の配布物から取り出す"
  if [ ! -d /workspace/nvgl/lib ] || [ ! -e "/workspace/nvgl/lib/libEGL_nvidia.so.$V" ]; then
    mkdir -p /workspace/nvgl && cd /workspace/nvgl && rm -rf drv lib
    curl -fsSL -o drv.run "https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run" || { log "★ ドライバ配布物の取得失敗"; exit 1; }
    sh drv.run -x --target drv > /dev/null 2>&1 || { log "★ 展開失敗"; exit 1; }
    mkdir -p lib && for n in libEGL_nvidia libnvidia-eglcore libnvidia-glcore libnvidia-glsi libnvidia-gpucomp libnvidia-tls; do cp drv/$n.so.$V lib/ 2>/dev/null; done
    rm -rf drv drv.run; cd - >/dev/null
  fi
  cp /workspace/nvgl/lib/* /usr/lib/x86_64-linux-gnu/ && ln -sf "libEGL_nvidia.so.$V" /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 && ldconfig
  log "  入れた: $(ls /workspace/nvgl/lib | tr '\n' ' ')"
fi
[ -f "$LP/libero/libero/__init__.py" ] || fetch code/libero_code.tar.zst "$LP" || { log "★ LIBERO コード失敗"; exit 1; }
[ -d "$LP/libero/libero/assets/textures" ] || fetch assets/libero_assets.tar.zst "$LP/libero/libero" || { log "★ アセット失敗"; exit 1; }
log "  アセット $(du -sh $LP/libero/libero/assets | cut -f1)、scenes $(ls $LP/libero/libero/assets/scenes | wc -l)(263 を期待)"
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

log "e3) R1 の重み(学習レーンが焼く)と r2t1sel 18k のアダプタ"
until [ -f "$W/model_r1base/.complete" ]; do sleep 30; done
AD=$W/ad_r2t1sel18k
if [ ! -s "$AD/adapter_model.safetensors" ]; then
  dl <<'PY' || { log "★ r2t1sel の取得失敗"; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t1sel_pod/ckpt_18000/*"],
                  ignore_patterns=["*optimizer.pt"], local_dir="/workspace/w/ad_dl")
PY
  rm -rf "$AD"; mv "$W/ad_dl/adapters/r2t1sel_pod/ckpt_18000" "$AD"; rm -rf "$W/ad_dl"
  for _f in "$AD"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
fi
bake() {  # bake <名前> <w>(w=1 はレッグそのもの = soup_from_adapters の a=b、それ以外は merge_alpha)
  local m=$W/model_$1
  [ -f "$m/.complete" ] && return 0
  rm -rf "$m"; log "  焼く $1(w=$2、空き $(df -BG /workspace | awk 'NR==2{print $4}'))"
  if [ "$2" = 1 ]; then
    "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$AD" --b "$AD" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_$1.log" 2>&1
  else
    "$PYT" "$KIT/oft_gpu/merge_alpha.py" --base "$W/model_r1base" --a "$AD" --w "$2" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_$1.log" 2>&1
  fi && touch "$m/.complete" || { log "★ $1 の焼き失敗"; tail -3 "$W/logs/bake_$1.log"; return 1; }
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
  [ "$(grep -oE 'エピソード [0-9]+' "$out/SUMMARY.txt" | grep -oE '[0-9]+')" -gt 0 ] 2>/dev/null && touch "$out/DONE"
  push
}
push() {
  dl <<'PY' || true
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="/workspace/w/eval", path_in_repo="results/pod1009", repo_id="katsukiono/parc2026-box",
    repo_type="dataset", commit_message="pod 10/09 eval", allow_patterns=["*/SUMMARY.txt", "*/DONE", "*/*.npz"])
print("  結果を HF へ", flush=True)
PY
}

log "f0) 前の評価(rp_eval_1009.sh)の終わりを待つ"
# 10/09 ユーザーの指示→ w=0.7 は測らない。e6)(0.7 の焼き)に入ったら前の評価を止めて、こちらを先に
until grep -qE "EVAL_DONE|e6\)" "$W/run_eval.log" 2>/dev/null; do sleep 60; done
if ! grep -q EVAL_DONE "$W/run_eval.log"; then
  for p in $(pgrep -f "rp_eval_1009.sh") $(pgrep -f "merge_alpha.py"); do kill "$p" 2>/dev/null; done
  sleep 5; rm -rf "$W/model_m07" "$W/model_m07.tmp_adapter"; log "  w=0.7 は飛ばした"
fi
getad() {  # getad <レッグ> <step> <置き場>
  [ -s "$3/adapter_model.safetensors" ] && return 0
  dl "$1" "$2" <<'PY' || return 1
import os, sys
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[f"adapters/{sys.argv[1]}/ckpt_{sys.argv[2]}/*"],
                  ignore_patterns=["*optimizer.pt"], local_dir="/workspace/w/ad_dl")
PY
  rm -rf "$3"; mv "$W/ad_dl/adapters/$1/ckpt_$2" "$3"; rm -rf "$W/ad_dl"
  for _f in "$3"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  [ -s "$3/adapter_model.safetensors" ]
}
soup() {  # soup <名前> <アダプタ a> <アダプタ b> = R1 + ½Δa + ½Δb
  local m=$W/model_$1
  [ -f "$m/.complete" ] && return 0
  rm -rf "$m"; log "  焼く $1(空き $(df -BG /workspace | awk 'NR==2{print $4}'))"
  "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$2" --b "$3" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_$1.log" 2>&1 \
    && touch "$m/.complete" || { log "★ $1 の焼き失敗"; tail -3 "$W/logs/bake_$1.log"; return 1; }
}
log "f1) アダプタ: r2t1sel 13.5k・r2tsel2 18k"
getad r2t1sel_pod 13500 "$W/ad_r2t1sel13k" || log "★ r2t1sel 13.5k の取得失敗"
getad r2tsel2_pod 18000 "$W/ad_r2tsel2_18k" || log "★ r2tsel2 18k の取得失敗"
for m in model_m05 model_m03 model_m07; do [ -f "$E/eval_${m#model_}_t2b/DONE" ] && rm -rf "$W/$m"; done  # 測り終えた焼き済みは消す(1 本 15GB)
log "f2) s1318(RIS だけのレッグの ckpt 平均)→ sx(r2t1sel と r2tsel2 の平均)"
for c in s1318 sx; do
  case $c in s1318) soup s1318 "$W/ad_r2t1sel13k" "$AD" || continue ;; sx) soup sx "$AD" "$W/ad_r2tsel2_18k" || continue ;; esac
  for ruler in t2colB t2 t2b; do t12 ${c}_$ruler "$W/model_$c" ${ruler}_tasks.txt 2; done
done
log "EVAL2_DONE"

#!/bin/bash
# 移行(118GB)を待たずに、作業に必要な最小構成だけ自前で作る(2026-09-08)。
#   移行中の /workspace/parc とは別の $W2 に作り、LIBERO-plus だけ移行済みのものを参照する
#   (LIBERO-plus は移行がほぼ終わっており、アセット 9.4GB は HF から消してある)。
#   要るもの: kit / finrepo(HF payload の code/) + oft_model(公開 HF 15GB) + venv_parc。
#   pools・runs・state・pi_base は使わない(Mac と HF に複製がある)。
#   使い方: nohup bash rp_fastsetup.sh > /workspace/fastsetup.log 2>&1 &
set -uo pipefail
W2=${W2:-/workspace/w2}
LP=${LP:-/workspace/parc/LIBERO-plus}
VB=/workspace/vb                       # 起動用(huggingface_hub のみ)。作成済みならそのまま
VENV=$W2/venv_parc; PY=$VENV/bin/python
KIT=$W2/kit; FIN=$W2/finrepo
OFT_REPO=${OFT_REPO:-Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata}
export HF_TOKEN=$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$W2" "$W2/logs"

log "0) 描画と apt(コンテナ層は毎回消える)"
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || \
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
apt-get update -qq > /dev/null 2>&1
apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 zstd curl bc unzip libmagickwand-dev > "$W2/logs/apt.log" 2>&1 || log "(apt 一部失敗)"
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q huggingface_hub; }

log "1) kit / finrepo (HF payload code/)"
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
flatten() {  # tar の中身が 1 段深い場合に持ち上げる(kit.tar.zst は中身が直に入る)
  local d=$1 probe=$2 sub
  [ -e "$d/$probe" ] && return 0
  sub=$(ls -d "$d"/*/ 2>/dev/null | head -1)
  [ -n "$sub" ] && [ -e "$sub/$probe" ] && { mv "$sub"* "$d"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
  [ -e "$d/$probe" ]
}
[ -f "$KIT/oft/train_oft_sft.py" ] || { rm -rf "$KIT"; mkdir -p "$KIT"; fetch code/kit.tar.zst "$KIT" || exit 1; flatten "$KIT" oft/train_oft_sft.py || { ls "$KIT"; log "★ kit の展開先が違う"; exit 1; }; }
[ -d "$KIT/finals_sub/vendor" ] || { log "★ kit に finals_sub/vendor が無い"; exit 1; }
[ -d "$FIN/compe/t3" ] || { rm -rf "$FIN"; mkdir -p "$FIN"; fetch code/finrepo.tar.zst "$FIN" || exit 1; flatten "$FIN" compe/t3 || { ls "$FIN"; log "★ finrepo の展開先が違う"; exit 1; }; }
[ -d "$FIN/compe/t3/assets/bddl_files/libero_t3" ] || { log "★ finrepo に T3 の bddl が無い"; exit 1; }
log "   kit $(du -sBM "$KIT" | cut -f1) / finrepo $(du -sBM "$FIN" | cut -f1)"

log "2) LIBERO 設定($LP を参照。移行済みを読むだけ)"
[ -f "$LP/libero/libero/__init__.py" ] || { log "★ LIBERO-plus が未移行"; exit 1; }
n_tex=$(ls "$LP/libero/libero/assets/textures" 2>/dev/null | wc -l)
[ "$n_tex" -ge 50 ] || log "  (注意: textures $n_tex 枚。移行が終わるまで Background/Light の描画が欠ける)"
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<CFGEOF
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFGEOF

log "3) oft_model(公開 15GB)"
if [ ! -f "$W2/oft_model/config.json" ]; then
  "$VB/bin/python" - <<EOF || exit 1
from huggingface_hub import snapshot_download
snapshot_download("$OFT_REPO", local_dir="$W2/oft_model", max_workers=16)
EOF
fi
ls "$W2/oft_model"/*_checkpoint.pt >/dev/null 2>&1 || { log "★ oft_model が不完全"; exit 1; }
log "   oft_model $(du -sBG "$W2/oft_model" | cut -f1)"

log "4) venv_parc (box_setup.sh、torch cu130)"
if [ ! -f "$VENV/rp_ok" ]; then
  if [ ! -x "$PY" ]; then
    if command -v uv >/dev/null; then uv venv --python 3.10 --seed "$VENV"; \
    elif command -v python3.10 >/dev/null; then python3.10 -m venv "$VENV"; \
    else python3 -m venv "$VENV"; fi
  fi
  VENV="$VENV" ROOT="$W2" HF_PAYLOAD="katsukiono/parc2026-box" bash "$KIT/oft_gpu/box_setup.sh" > "$W2/logs/box_setup.log" 2>&1 || { log "★ box_setup 失敗"; tail -20 "$W2/logs/box_setup.log"; exit 1; }
  "$VENV/bin/pip" install -q msgpack requests Wand || exit 1
  PYTHONPATH="$KIT/finals_sub/vendor" "$PY" -c "import msgpack, requests, mujoco, robosuite, peft, transformers; print('  deps OK')" || exit 1
  touch "$VENV/rp_ok"
fi
log "   venv $(du -sBG "$VENV" | cut -f1)"

log "5) 検証: fork transformers と描画"
PYTHONPATH="$KIT/finals_sub/vendor" "$PY" - <<'EOF' || exit 1
import transformers, pathlib
p = pathlib.Path(transformers.__file__).resolve()
print("  transformers", transformers.__version__, p.parent.parent.name)
assert "vendor" in str(p), f"★ fork でない transformers を掴んでいる: {p}"
EOF
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" "$PY" - <<'EOF' || log "★ 描画ベンチ失敗(EGL)"
import os, time, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><geom size='.1'/></body></worldbody></mujoco>")
d = mujoco.MjData(m); r = mujoco.Renderer(m, 128, 128)
t0 = time.time()
for _ in range(50): mujoco.mj_step(m, d); r.update_scene(d); r.render()
print(f"  描画 {50/(time.time()-t0):.0f} fps (EGL が効いていれば 100 fps 以上)")
EOF
log "FASTSETUP_DONE W2=$W2 (du $(du -sBG /workspace | cut -f1))"

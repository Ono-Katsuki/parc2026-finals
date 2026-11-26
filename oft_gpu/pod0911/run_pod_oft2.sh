#!/bin/bash
# t3synth ckpt_21000 を焼いて土台にし、同データで +21000 step 継続(LEG=t3synth2)。評価は最終のみ
set -u
ROOT=/workspace/w2; KIT=$ROOT/kit; PY=$ROOT/venv_parc/bin/python; P=$ROOT/state
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date "+%m/%d %H:%M") $*"; }
M=$ROOT/model_t3synth21000
if [ ! -e "$M/config.json" ]; then
  log "土台焼き込み t3synth ckpt_21000 → $M"
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/model_f5rep27000" --a "$ROOT/runs/t3synth_s0/ckpt_21000" --b "$ROOT/runs/t3synth_s0/ckpt_21000" \
    --vendor "$KIT/finals_sub/vendor" --out "$M" > "$P/logs/bake_base_t3synth21000.log" 2>&1 || { log "★ 焼き込み失敗"; tail -5 "$P/logs/bake_base_t3synth21000.log"; rm -rf "$M"; exit 1; }
fi
log "継続学習開始 LEG=t3synth2"
ROOT=$ROOT KIT=$KIT LP=$ROOT/LIBERO-plus FIN=$ROOT/finrepo VENV=$ROOT/venv_parc LEG=t3synth2 BASE_OVERRIDE=$M \
  DATA=$ROOT/pools/data_t3oft_synth STEPS=21000 SAVE_EVERY=7000 EVAL_STEPS="21000" \
  bash $ROOT/rp_t3_oft.sh > $P/logs/t3synth2_oft.log 2>&1
log "RUN_POD_OFT2_DONE rc=$?"

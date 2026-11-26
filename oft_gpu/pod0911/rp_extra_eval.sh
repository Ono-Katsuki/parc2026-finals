#!/bin/bash
# usage: rp_extra_eval.sh <step>  (t3synth の ckpt を焼き、ベンチ34×2 と 学習44タスク×3(合成init、配布4本は先頭が公式init) を評価)
set -u
ROOT=/workspace/w2; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
PY=$ROOT/venv_parc/bin/python; P=$ROOT/state; RES=$P/results; VENDOR=$KIT/finals_sub/vendor
X=$ROOT/extra; EV=$X/extra/eval_t3_policy.py
s=$1; name=t3synth$s; RUN=$ROOT/runs/t3synth_s0; BASE=$ROOT/model_f5rep27000
M=$ROOT/model_x$name; SRV=$ROOT/srv_x$name; PORT=8321
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date "+%m/%d %H:%M") $*"; }
[ -s "$RUN/ckpt_$s/adapter_model.safetensors" ] || { log "★ ckpt_$s が無い"; exit 1; }
if [ ! -e "$M/config.json" ]; then
  log "[$name] 焼き込み"
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$BASE" --a "$RUN/ckpt_$s" --b "$RUN/ckpt_$s" \
    --vendor "$VENDOR" --out "$M" > "$P/logs/bake_x$name.log" 2>&1 || { log "★ 焼き込み失敗"; tail -5 "$P/logs/bake_x$name.log"; rm -rf "$M"; exit 1; }
fi
rm -rf "$SRV"; mkdir -p "$SRV/model_weights/policy"
cp "$KIT/finals_sub/policy_server.py" "$SRV/"; ln -s "$VENDOR" "$SRV/vendor"
for f in "$M"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$SRV/model_weights/";; *) ln -s "$f" "$SRV/model_weights/policy/";; esac; done
ln -s "$KIT/finals_sub/model_weights/hf_cache" "$SRV/model_weights/hf_cache" 2>/dev/null || ln -s "$ROOT/oft_model" "$SRV/model_weights/hf_cache" 2>/dev/null || true
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
setsid "$PY" "$SRV/policy_server.py" --port $PORT > "$P/logs/srv_x$name.log" 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:$PORT/health && break
  if grep -q Traceback "$P/logs/srv_x$name.log" 2>/dev/null; then log "★ サーバ起動失敗"; tail -10 "$P/logs/srv_x$name.log"; kill $SP; exit 1; fi
  sleep 5
done
log "[$name] ベンチ 34×2"
PARC_FIN="$FIN" "$PY" "$EV" --bddl-dir "$X/work/t3_bench" --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 \
  --out "$RES/t3_x${name}_bench.json" > "$P/logs/eval_t3_x${name}_bench.log" 2>&1
grep -E "★ 成功|掴めた|使い切り|累計" "$P/logs/eval_t3_x${name}_bench.log" | tail -4
log "[$name] 学習タスク(合成init) 44×3"
PARC_FIN="$FIN" "$PY" "$EV" --bddl-dir "$X/work/t3_pool/train" --init-dir "$X/work/t3_pool_init_synth" --only-solved "$X/extra/synth_stems" \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 3 \
  --out "$RES/t3_x${name}_synthlearned.json" > "$P/logs/eval_t3_x${name}_synthlearned.log" 2>&1
grep -E "★ 成功|掴めた|使い切り|累計" "$P/logs/eval_t3_x${name}_synthlearned.log" | tail -4
kill $SP 2>/dev/null; wait $SP 2>/dev/null
rm -rf "$SRV" "$M"; log "[$name] 焼き込み削除 EXTRA_EVAL_DONE $s"

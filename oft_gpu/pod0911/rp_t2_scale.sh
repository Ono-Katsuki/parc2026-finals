#!/bin/bash
# usage: rp_t2_scale.sh <scale> <port>  — model_f5rep27000 を推論倍率 <scale> で t2 物差し(40×4, seed0 200)を評価
set -u
ROOT=/workspace/w2; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; PY=$ROOT/venv_parc/bin/python; P=$ROOT/state; RES=$P/results; VENDOR=$KIT/finals_sub/vendor
S=$1; PORT=$2; M=$ROOT/model_f5rep27000; tag=$(echo "$S" | tr -d .); name=f5rep27000s${tag}_t2; out=$RES/eval_$name
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date "+%m/%d %H:%M") $*"; }
log "[$name] 開始 scale=$S port=$PORT"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
env PARC_OFT_MODEL="$M" PARC_ACT_SCALE="$S" PYTHONPATH="$VENDOR:$KIT/oft" setsid "$PY" "$KIT/oft_gpu/oft_server_scale.py" --port "$PORT" > "$P/logs/srv12_$name.log" 2>&1 < /dev/null &
SRV=$!
for i in $(seq 1 180); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$P/logs/srv12_$name.log" 2>/dev/null && { log "★ サーバ起動失敗"; tail -12 "$P/logs/srv12_$name.log"; kill $SRV; exit 1; }; sleep 5; done
mkdir -p "$out" "$P/t1csv"
env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_EVAL=1 PARC_SEED0=200 PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$KIT/work/evalcfg/t2_tasks.txt" \
  PARC_OUT="$out" PARC_MODEL_PATH="$M" PARC_T1_TASKS_CSV="$P/t1csv/$name.csv" "$PY" "$KIT/work/collect_dpo.py" 4 40 > "$P/logs/eval_$name.log" 2>&1
rc=$?; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
n=$(ls "$out"/*.npz 2>/dev/null | wc -l); [ "$rc" -eq 0 ] && [ "$n" -gt 0 ] && touch "$out/DONE"
log "[$name] 完了 rc=$rc npz=$n T2_SCALE_DONE $S"

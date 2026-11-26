#!/bin/bash
# ★ 11/02 OFT の ckpt(LoRA アダプタ)を R1 の重みに焼いて物差しで測る(R2 の box_chain の評価レーンと同じ: oft_gpu/oft_server_ab.py +
#   collect_dpo、PARC_SEED0 200・4 本・PARC_TASKS_LENIENT)。結果は results/eval_<名前>_<物差し>(R2 の eval_r1sub_* と同じ形 → ruler_compare.py で対)。
#   物差し: t2(40 課題)・t2colB(70)・t1r(90)= 4 本・seed 200〜 / memE2 = $P/r3t2m3_memE.txt の 400 課題を init 0・seed 42 で 1 本(π の memG と同じ組)。
#   記録 records/2026-10-30/r3x.md「11/02 OFT へ」。
#   usage: bash ~/r3x/oft_ruler_eval.sh <アダプタ dir | 焼いた重み dir> <名前> <t2|t2colB|t1r|memE2> [port 既定 8105] >> ~/data/parc/oft_ruler_eval.log 2>&1
set -uo pipefail
SRC=$1; NAME=$2; RU=$3; PORT=${4:-8105}
ROOT=/work; KIT=$ROOT/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; VENDOR=$KIT/finals_sub/vendor
EPS=4; S0=200
case $RU in t1r) TF=$KIT/work/evalcfg/t1_ruler_tasks.txt;; t2) TF=$KIT/work/evalcfg/t2_tasks.txt;; t2colB) TF=$KIT/work/evalcfg/t2colB_tasks.txt;;
  memE2) TF=$P/r3t2m3_memE.txt; EPS=1; S0=42;; *) echo "★ 物差しは t1r/t2/t2colB/memE2"; exit 1;; esac
OUT=$P/evalpart/eval_${NAME}_$RU; RES=$P/results/eval_${NAME}_$RU
say() { echo "$(date -u '+%m/%d %H:%M:%S') oft_ruler[$NAME $RU]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
[ -f "$RES/DONE" ] && { say "測り済み"; exit 0; }
[ -s "$TF" ] || { say "★ $TF が無い"; exit 1; }
MODEL=$SRC
if [ -f "$SRC/adapter_model.safetensors" ]; then   # LoRA → R1 の重みに焼く(一度だけ、錠で直列)
  MODEL=$ROOT/merged_$NAME
  ( flock -w 3600 9 || exit 1
    if [ ! -f "$MODEL/.complete" ]; then
      rm -rf "$MODEL"; say "焼く $SRC → $MODEL"
      "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/model_r1base" --a "$SRC" --b "$SRC" --vendor "$VENDOR" --out "$MODEL" > "$ROOT/merge_$NAME.log" 2>&1 \
        && touch "$MODEL/.complete" || { rm -rf "$MODEL"; say "★ 焼きに失敗($ROOT/merge_$NAME.log)"; exit 1; }
    fi ) 9>"$ROOT/.merge_$NAME.lock" || exit 1
fi
[ -f "$MODEL/config.json" ] || { say "★ $MODEL に重みが無い"; exit 1; }
for _ in $(seq 1 240); do [ "$(gpu_free)" -ge "${OFT_EVAL_NEED:-20000}" ] && break; sleep 30; done
mkdir -p "$OUT"
( cd "$KIT" && exec env PARC_OFT_MODEL="$MODEL" PYTHONPATH="$VENDOR:$KIT/oft" "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port "$PORT" ) > "$P/oftsrv_${NAME}_$RU.log" 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$P/oftsrv_${NAME}_$RU.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
NT=$(grep -c . "$TF"); say "測る: $NT 課題 × $EPS 本(seed0 $S0、GPU の空き $(gpu_free) MiB)"
( cd "$KIT" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="/work/LIBERO-plus:$KIT" PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 && \
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_EVAL=1 PARC_SEED0=$S0 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$TF" \
      PARC_OUT="$OUT" PARC_MODEL_PATH="$MODEL" PARC_T1_TASKS_CSV="$ROOT/t1csv_oft_${NAME}_$RU.csv" \
      "$PY" work/collect_dpo.py "$EPS" "$NT" ) > "$P/oft_col_${NAME}_$RU.log" 2>&1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
got=$(ls "$OUT" 2>/dev/null | grep -c npz); say "結果 $got / $NT 課題"
if [ "$got" -ge $((NT * 95 / 100)) ]; then rm -rf "$RES"; cp -r "$OUT" "$RES"; touch "$RES/DONE"; say "OFT_RULER_DONE $RES"; else say "★ 欠けが多い → DONE を付けない"; fi

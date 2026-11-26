#!/bin/bash
# 自己蒸留(棄却サンプリング)用の収集(2026-09-08)。
#   教師は **我々の OFT 自身**(既定 model_f5rep27000。soup があれば SELF_MODEL で指定)。
#   π 教師の天井([[parc2026-f5x-weak-category-data]] で確認)に縛られない素材を作るのが狙い。
#   collect_dpo は success = done ∧ 非衝突 だけを保存するので、出力はそのまま棄却サンプリング済み。
#   ★ 物差し(t2_tasks 40 / t1_ruler 90)は PARC_EVAL を付けない限り collect_dpo が除外する = 学習に混ぜても漏洩しない。
#   カテゴリは弱い順(Objects Layout → Sensor Noise → Robot Initial States)。1 サーバ 1 クライアント。
#   使い方: nohup bash rp_self_collect.sh > state/logs/self_collect.log 2>&1 &
#   ノブ: SELF_MODEL CATS EP PORT MAX_HOURS TRAIN_GUARD(学習が遅くなったら止める秒/step)
set -uo pipefail
ROOT=${ROOT:-/workspace/w2}; KIT=${KIT:-/workspace/parc/kit}; LP=${LP:-/workspace/parc/LIBERO-plus}
VENV=${VENV:-$ROOT/venv_parc}; PY=$VENV/bin/python
P=${P:-$ROOT/state}; POOL=${POOL:-$ROOT/pools/pool_self_oft}
SELF_MODEL=${SELF_MODEL:-$ROOT/model_f5rep27000}
CATS=${CATS:-"Objects Layout|Sensor Noise|Robot Initial States|Camera Viewpoints"}
EP=${EP:-4}; PORT=${PORT:-8190}; SEED0=${SEED0:-900}; MAX_STEPS=${MAX_STEPS:-300}
TAKE=${TAKE:-120}                      # 1 パスで回すタスク数(カテゴリごと)
MAX_HOURS=${MAX_HOURS:-6}
TRAIN_GUARD=${TRAIN_GUARD:-0.90}       # 学習がこれより遅くなったら収集を止める
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
mkdir -p "$P/logs" "$POOL" "$P/t1csv"
log() { echo "$(date '+%m/%d %H:%M') $*"; }
T0=$(date +%s)

[ -e "$SELF_MODEL/config.json" ] || { log "★ 教師モデルが無い: $SELF_MODEL"; exit 1; }
log "教師 = $SELF_MODEL / 出力 = $POOL / カテゴリ = $CATS"

# サーバ(1 本だけ)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
env PARC_OFT_MODEL="$SELF_MODEL" PARC_ACT_SCALE="${SCALE:-1.0}" PYTHONPATH="$KIT/finals_sub/vendor:$KIT/oft" \
  setsid "$PY" "$KIT/oft_gpu/oft_server_scale.py" --port "$PORT" > "$P/logs/srv_self_$PORT.log" 2>&1 < /dev/null &
SRV=$!
for i in $(seq 1 180); do
  curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break
  grep -q Traceback "$P/logs/srv_self_$PORT.log" 2>/dev/null && { log "★ サーバ起動失敗"; tail -12 "$P/logs/srv_self_$PORT.log"; exit 1; }
  sleep 5
done
log "サーバ起動 :$PORT"
trap 'kill $SRV 2>/dev/null; log "サーバ停止"; exit 0' TERM INT

slow_train() {  # 学習が TRAIN_GUARD より遅ければ 0(=遅い)
  local s; s=$(grep -oE "[0-9.]+秒/step" "$P/logs/train_none.log" 2>/dev/null | tail -1 | tr -d '秒/step')
  [ -z "$s" ] && return 1
  awk -v a="$s" -v b="$TRAIN_GUARD" 'BEGIN{exit !(a+0 > b+0)}'
}

pass=0
while :; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -ge "$MAX_HOURS" ] && { log "上限 $MAX_HOURS 時間"; break; }
  slow_train && { log "★ 学習が $TRAIN_GUARD 秒/step より遅い。収集を止める"; break; }
  pass=$((pass + 1))
  IFS='|' read -ra CA <<< "$CATS"
  for cat in "${CA[@]}"; do
    slow_train && break
    tf=$P/self_tasks_${PORT}_${pass}_$(echo "$cat" | tr ' ' '_').txt
    # ★ 物差し(t2_tasks 40 / t1_ruler 90)と旧 eval7 を必ず除く。collect_dpo は eval7 しか外さない
    "$PY" "$KIT/oft_gpu/rp_pick_tasks.py" --tc "$KIT/work/evalcfg/tc.json" --cat "$cat" \
      --exclude "$KIT/work/evalcfg/t2_tasks.txt" --exclude "$KIT/work/evalcfg/t1_ruler_tasks.txt" \
      --exclude-csv "$KIT/work/eval7/eval_set_7cat.csv" --exclude-csv "$KIT/work/eval7/eval_set_7cat_confirm.csv" \
      --exclude-csv "$KIT/work/eval7/eval_set_noise_strat.csv" \
      --dedupe "$POOL" --seed $((20260908 + pass)) --out "$tf" > "$P/logs/pick_self_${PORT}_${pass}.log" 2>&1 || { log "★ pick 失敗 $cat"; continue; }
    # ランク表の先頭 TAKE 件(pass ごとにずらす)
    n=$(grep -c "" "$tf"); off=$(( (pass - 1) * TAKE % (n > TAKE ? n : TAKE + 1) ))
    sed -n "$((off + 1)),$((off + TAKE))p" "$tf" > "$tf.slice"
    # 二重の安全網: 物差しの id を文字列一致でも落とす
    grep -v -x -F -f "$KIT/work/evalcfg/t2_tasks.txt" "$tf.slice" 2>/dev/null | \
      grep -v -x -F -f "$KIT/work/evalcfg/t1_ruler_tasks.txt" > "$tf.slice2" || true
    mv -f "$tf.slice2" "$tf.slice"
    m=$(grep -c "" "$tf.slice"); [ "$m" -eq 0 ] && continue
    before=$(ls "$POOL"/*.npz 2>/dev/null | wc -l)
    log "  pass $pass [$cat] $m タスク × $EP ep (プール $before 本)"
    # ★ oft_server_scale.py は素の JSON サーバ(/health も msgpack も無い)。
    #   PARC_POLICY_PROTO=official を付けると /health 待ちで 120 秒後に必ず落ちる(9/8 実測)。
    #   t12_eval と同じ「PARC_POLICY_URL だけ」の話し方にする。
    env PARC_POLICY_URL="http://127.0.0.1:$PORT" \
        PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$tf.slice" PARC_TASKS_LENIENT=1 \
        PARC_OUT="$POOL" PARC_SEED0="$((SEED0 + pass))" PARC_MAX_STEPS="$MAX_STEPS" \
        PARC_MODEL_PATH="$SELF_MODEL" PARC_T1_TASKS_CSV="$P/t1csv/self_${PORT}_${pass}.csv" \
        "$PY" "$KIT/work/collect_dpo.py" "$EP" 100000 > "$P/logs/collect_self_${PORT}_${pass}.log" 2>&1
    grep -E "成功|秒/本|Traceback|RuntimeError" "$P/logs/collect_self_${PORT}_${pass}.log" | tail -3
    now=$(ls "$POOL"/*.npz 2>/dev/null | wc -l)
    if [ "${now:-0}" -eq "${before:-0}" ]; then
      log "  ★ このパスで 1 本も増えなかった。収集器のログ末尾:"; tail -6 "$P/logs/collect_self_${PORT}_${pass}.log"
      fails=$((${fails:-0} + 1)); [ "$fails" -ge 2 ] && { log "★ 2 回連続で増えない。収集を止める"; break 2; }
    else fails=0; fi
    "$PY" "$KIT/oft_gpu/rp_tally.py" --pool "$POOL" --cat "$cat" --brief 2>/dev/null
  done
done
kill $SRV 2>/dev/null
log "SELF_COLLECT_DONE $(ls "$POOL"/*.npz 2>/dev/null | wc -l) ファイル (du $(du -sBG /workspace | cut -f1))"

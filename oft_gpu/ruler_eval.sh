#!/bin/bash
# ★ 11/02 暗記した π(r3t1ms・r3t2m3)を「初期状態が変わる」物差し(t1r・t2・t2colB = 課題 × init 0〜3、seed 200〜)で測り、
#   R2 の OFT(results/eval_r1sub_*・eval_r2t1sel18k_*)と本ごとに比べる。最終評価は「評価エピソード数を増やして実施」= 1 課題に複数の init の
#   可能性があり、π の上積み(init 0 の暗記)が消えるなら OFT の方が強い(ユーザーの指示)。記録 records/2026-10-30/r3x.md。
#   設定は r3_pi.sh の eval_ck と同じ(4 本・seed0 200・init 0〜3・collect_dpo・PARC_TASKS_LENIENT)。サーバは提出の G 版と同じく env なし + PARC_GOLDEN=0。
#   ポートの既定 8560(eval_r3t3m_box2.sh はこのポートが動いている間 T3 の評価を始めない)。GPU の空き 20GB を待つ。
#   usage: bash ~/r3x/ruler_eval.sh <policy dir> <名前> <t1r|t2|t2colB> [port] >> ~/data/parc/ruler_eval.log 2>&1
set -uo pipefail
POL=$1; NAME=$2; RU=$3; PORT=${4:-8560}
K=/work/kit; P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python; S=/work/ruler_srv_${NAME}_$RU
EPS=4; S0=200
case $RU in t1r) TF=$K/work/evalcfg/t1_ruler_tasks.txt;; t2) TF=$K/work/evalcfg/t2_tasks.txt;; t2colB) TF=$K/work/evalcfg/t2colB_tasks.txt;;
  memG) case $NAME in r3t1*) TF=$P/r3t1m_memE.txt;; *) TF=$P/r3t2m3_memE.txt;; esac; EPS=1; S0=42;;   # ★ 11/02 init 0・seed 42 の 400 課題(評価レーンの memG と同じ組・名前)
  *) echo "★ 物差しは t1r/t2/t2colB/memG"; exit 1;; esac
OUT=$P/evalpart/r3_${NAME}_$RU; RES=$P/results/r3_${NAME}_$RU
say() { echo "$(date -u '+%m/%d %H:%M:%S') ruler_eval[$NAME $RU]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
[ -f "$POL/model.safetensors" ] || { say "★ $POL が無い"; exit 1; }
[ -s "$TF" ] || { say "★ $TF が無い"; exit 1; }
[ -f "$RES/DONE" ] && { say "測り済み($RES)"; exit 0; }
for _ in $(seq 1 120); do [ "$(gpu_free)" -ge "${RULER_NEED:-20000}" ] && break; sleep 30; done
rm -rf "$S" "$OUT"; mkdir -p "$S/model_weights" "$OUT" /work/pi
cp "$K/finals_pi/policy_server.py" "$S/"; ln -s "$K/finals_pi/vendor" "$S/vendor"; ln -s "$POL" "$S/model_weights/policy"
ln -s "$K/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 "$PY" policy_server.py --port "$PORT" > "$P/ruler_srv_${NAME}_$RU.log" 2>&1 ) &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; grep -q Traceback "$P/ruler_srv_${NAME}_$RU.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
NT=$(grep -c . "$TF"); say "測る: $NT 課題 × $EPS 本(seed0 $S0、GPU の空き $(gpu_free) MiB)"
( cd "$K" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="/work/LIBERO-plus:$K" PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 && \
  env PARC_EVAL=1 PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_SEED0=$S0 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
      PARC_TC="$K/work/evalcfg/tc.json" PARC_TASKS="$TF" PARC_OUT="$OUT" PARC_MODEL_PATH="$POL" PARC_T1_TASKS_CSV="/work/pi/t1csv_ruler_${NAME}_$RU.csv" \
      "$HOME/venv_pi/bin/python" work/collect_dpo.py "$EPS" "$NT" ) > "$P/ruler_col_${NAME}_$RU.log" 2>&1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
got=$(ls "$OUT" 2>/dev/null | grep -c npz)
say "結果 $got / $NT 課題"
if [ "$got" -ge $((NT * 95 / 100)) ]; then rm -rf "$RES"; cp -r "$OUT" "$RES"; touch "$RES/DONE"; say "RULER_DONE $RES"; else say "★ 欠けが多い → DONE を付けない"; fi

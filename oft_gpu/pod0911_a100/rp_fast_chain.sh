#!/bin/bash
# 2026-09-11: 高速自己ロールアウト(推論倍率 SCALE、成功=done∧非衝突だけ保存)を集めて f5rep 27k に継続学習し、t2 物差しで対応比較する。
#   1) 収集 3 並列 × MAX_HOURS  2) build_fast_data(jerk 上位 25% 除外)  3) rp_t3_oft.sh(LEG=f5fast, stride 8, 評価無し)
#   4) アダプタ HF 退避  5) 焼き込み → t2 40×4(seed0 200) → t2_compare で基準(eval_f5rep27000s10_t2)と比較
#   使い方: nohup bash rp_fast_chain.sh > state/logs/fast_chain.log 2>&1 &
#   ノブ: SCALE(1.25) COLLECT_HOURS(1.0) STEPS(6000) SAVE_EVERY(3000)
set -uo pipefail
ROOT=/workspace/w2; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; PY=$ROOT/venv_parc/bin/python; P=$ROOT/state; RES=$P/results
SCALE=${SCALE:-1.25}; COLLECT_HOURS=${COLLECT_HOURS:-1.0}; STEPS=${STEPS:-6000}; SAVE_EVERY=${SAVE_EVERY:-3000}
LEG=f5fast; BASE=$ROOT/model_f5rep27000
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf MPLBACKEND=Agg
log() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$P/logs" "$RES"
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || { apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1; }
mkdir -p ~/.libero; L=$LP/libero/libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n" $L $L $L $L $L > ~/.libero/config.yaml
[ -e "$BASE/config.json" ] || { log "★ 土台が無い $BASE"; exit 1; }

# 1) 収集(3 並列、カテゴリを分担、物差しは除外される)
log "1) 収集 scale=$SCALE × $COLLECT_HOURS h × 3"
MH=$(python3 -c "import math;print(max(1,math.ceil($COLLECT_HOURS)))")
i=0
for cats in "Objects Layout" "Robot Initial States" "Sensor Noise|Camera Viewpoints"; do
  i=$((i+1)); port=$((8190+i))
  KIT=$KIT LP=$LP SCALE=$SCALE CATS="$cats" PORT=$port SEED0=$((950+i*10)) POOL=$ROOT/pools/pool_self_fast_$port MAX_HOURS=$MH TAKE=60 EP=4 \
    nohup bash $ROOT/rp_self_collect_fast.sh > "$P/logs/self_fast_$port.log" 2>&1 < /dev/null &
  echo $! > "$P/self_fast_$port.pid"
done
# COLLECT_HOURS 経過で止める(MAX_HOURS は整数なので自前で締める)
deadline=$(( $(date +%s) + $(python3 -c "print(int($COLLECT_HOURS*3600))") ))
while :; do
  alive=0; for f in "$P"/self_fast_*.pid; do kill -0 "$(cat "$f")" 2>/dev/null && alive=$((alive+1)); done
  [ "$alive" -eq 0 ] && break
  [ "$(date +%s)" -ge "$deadline" ] && { log "  収集を締める"; for f in "$P"/self_fast_*.pid; do kill -TERM "$(cat "$f")" 2>/dev/null; done; sleep 20; pkill -f "collect_dpo[.]py" ; pkill -f "oft_server_scale[.]py"; break; }
  sleep 60
done
sleep 5
for port in 8191 8192 8193; do log "  pool_$port: $(ls $ROOT/pools/pool_self_fast_$port/*.npz 2>/dev/null | wc -l) files"; done

# 2) データ化
log "2) データ化"
rm -rf "$ROOT/pools/data_$LEG"
"$PY" "$ROOT/build_fast_data.py" --pools "$ROOT/pools/pool_self_fast_8191,$ROOT/pools/pool_self_fast_8192,$ROOT/pools/pool_self_fast_8193" \
  --out "$ROOT/pools/data_$LEG" --tc "$KIT/work/evalcfg/tc.json" --jerk-drop 0.25 | tee -a "$P/logs/build_$LEG.log"
n=$(ls "$ROOT/pools/data_$LEG"/*.npz 2>/dev/null | wc -l); [ "$n" -ge 4 ] || { log "★ データが少ない ($n)"; exit 1; }

# 3) 学習(f5rep 27k 起点、OFT 産なので stride 8、T3 評価は無し)
log "3) 学習 $LEG steps=$STEPS"
ROOT=$ROOT KIT=$KIT LP=$LP FIN=$ROOT/finrepo VENV=$ROOT/venv_parc LEG=$LEG BASE_OVERRIDE=$BASE STRIDE=8 \
  DATA=$ROOT/pools/data_$LEG STEPS=$STEPS SAVE_EVERY=$SAVE_EVERY EVAL_STEPS="" \
  bash $ROOT/rp_t3_oft.sh > "$P/logs/${LEG}_oft.log" 2>&1
log "  学習 rc=$? ckpt: $(ls $ROOT/runs/${LEG}_s0 2>/dev/null | tr '\n' ' ')"
[ -s "$ROOT/runs/${LEG}_s0/ckpt_$STEPS/adapter_model.safetensors" ] || { log "★ 終点 ckpt が無い"; tail -8 "$P/logs/${LEG}_oft.log"; exit 1; }

# 4) HF 退避
export HF_TOKEN=$(tr "\0" "\n" < /proc/1/environ | grep "^HF_TOKEN=" | cut -d= -f2-)
for s in $(ls $ROOT/runs/${LEG}_s0 | sed -n 's/^ckpt_//p'); do
  "$PY" - "$s" <<PY
import sys
from huggingface_hub import upload_folder
s=sys.argv[1]
upload_folder(repo_id="katsukiono/parc2026-box", repo_type="dataset", folder_path="$ROOT/runs/${LEG}_s0/ckpt_"+s, path_in_repo="runs/$LEG/ckpt_"+s)
print("HF_UP_OK", s)
PY
done
"$PY" - <<PY
from huggingface_hub import upload_folder
upload_folder(repo_id="katsukiono/parc2026-box", repo_type="dataset", folder_path="$ROOT/pools/data_$LEG", path_in_repo="pools/data_$LEG", allow_patterns=["*.json","*.md"])
PY

# 5) 焼いて t2 物差し(倍率 1.0)
M=$ROOT/model_${LEG}${STEPS}
log "5) 焼き込み → $M"
"$PY" "$KIT/oft_gpu/soup_from_adapters_gpu.py" --base "$BASE" --a "$ROOT/runs/${LEG}_s0/ckpt_$STEPS" --b "$ROOT/runs/${LEG}_s0/ckpt_$STEPS" \
  --vendor "$KIT/finals_sub/vendor" --out "$M" > "$P/logs/bake_${LEG}${STEPS}.log" 2>&1 || { log "★ 焼き込み失敗"; tail -5 "$P/logs/bake_${LEG}${STEPS}.log"; exit 1; }
MODEL=$M NAME=${LEG}${STEPS}_t2 bash $ROOT/rp_t2_eval_model.sh 8184 2>&1 | tee -a "$P/logs/t2_${LEG}.log"
"$PY" "$ROOT/t2_compare.py" "$RES/eval_f5rep27000s10_t2" "$RES/eval_${LEG}${STEPS}_t2" | tee -a "$P/logs/t2_${LEG}.log"
log "FAST_CHAIN_DONE"

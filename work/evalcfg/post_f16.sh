#!/bin/bash
# F16 収集完了後の検証と後片付けを一括で回す。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
LOG=work/evalcfg/post_f16.log
echo "=== post_f16 開始 $(date '+%m/%d %H:%M:%S') ===" >> "$LOG"

# 1) 収集の完了を待つ
while pgrep -f "collect_dpo.py 4 821" > /dev/null; do sleep 60; done
echo "収集終了を確認 $(date '+%H:%M:%S')  npz $(ls -1 work/pool_oft/*.npz | wc -l | tr -d ' ') 件" >> "$LOG"

# 2) OFT サーバを止めて 15GB を返す（π₀.₅ の holdout 測定に使う）
pkill -f oft_server.py || true
sleep 5

# 3) ラベル生成（監査 P1-3。既定出力の pool_labels.csv は絶対に上書きしない）
./venv/bin/python work/build_labels.py work/pool_oft work/pool_oft_labels.csv >> "$LOG" 2>&1

# 4) サイドカー manifest + フォレンジック検証（監査 P0-1）
./venv/bin/python work/verify_pool_oft.py >> "$LOG" 2>&1

# 5) π₀.₅ ベースを f16_holdout で測る（F16 判定の対照。state は本番規約 axisangle）
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PARC_CACHE="$HFC"
export PARC_STATE=axisangle
export PARC_SEED0=42
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/f16_holdout.txt"
echo "=== π₀.₅ ベース holdout 測定開始 $(date '+%H:%M:%S') ===" >> "$LOG"
PARC_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy" \
PARC_OUT=work/base_f16_holdout \
  ./venv/bin/python work/collect_dpo.py 4 39 >> work/evalcfg/base_f16.log 2>&1
echo "=== 完了 $(date '+%H:%M:%S')  npz $(ls -1 work/base_f16_holdout/*.npz 2>/dev/null | wc -l | tr -d ' ')/39 ===" >> "$LOG"

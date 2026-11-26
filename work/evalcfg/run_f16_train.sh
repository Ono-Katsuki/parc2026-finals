#!/bin/bash
# F16 1本目: OFT の成功軌跡 1,759 本で π₀.₅ を SFT → f16_holdout で対応比較。
#   ★ stride 8（OFT産・監査P1-4） ★ axisangle（本番規約・監査P0-2、既定）
#   ★ ラベルは pool_oft_labels.csv（監査P1-3）
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
unset PARC_POLICY_URL
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PARC_CACHE="$HFC"

RUN=work/sft_runs/f16_all_1000
echo "=== F16 学習開始 $(date '+%m/%d %H:%M:%S') ==="
./venv/bin/python work/train_sft_pi05.py --out "$RUN" --save-full \
  --data work/pool_oft --labels work/pool_oft_labels.csv \
  --boundary-stride 8 --lr 2.5e-5 --surface expert --steps 1000 --holdout 0 \
  > "${RUN}.train.log" 2>&1 || { echo "★ 学習失敗"; exit 1; }

echo "=== 評価開始 $(date '+%m/%d %H:%M:%S') ==="
export PARC_STATE=axisangle PARC_SEED0=42
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/f16_holdout.txt"
PARC_POLICY="${RUN}/checkpoint" PARC_OUT=work/sft_eval/f16_all_1000 \
  ./venv/bin/python work/collect_dpo.py 4 39 \
  > "${RUN}.eval.log" 2>&1 || echo "★ 評価異常終了（途中まで集計）"

./venv/bin/python work/summarize_sft_eval.py work/sft_eval/f16_all_1000 work/base_f16_holdout \
  | tee -a work/evalcfg/f16_results.txt
got=$(ls -1 work/sft_eval/f16_all_1000/*.npz 2>/dev/null | wc -l | tr -d ' ')
[ "${got:-0}" -ge 30 ] && rm -rf "${RUN}/checkpoint" && echo "チェックポイント削除"
echo "=== F16 完了 $(date '+%m/%d %H:%M:%S') ==="

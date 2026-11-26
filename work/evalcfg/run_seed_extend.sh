#!/bin/bash
# holdout 40 タスクを seed 46-49 でも測る。**ベース側から先に取る。**
#
# なぜ要るか：exec-weight の 3 条件はすべて成功率・衝突率とも良い側に出たが、
# 不一致対が 16〜18 しかなく McNemar が有意にならない。タスクは増やせない
# （40 以外は学習に使ったのでリークする）ので、seed で標本を倍にする。
#
# ★ ベースの実測はプールに seed 42-45 分しか無い。46-49 で比べるには
#   ベースも同じ seed で測り直す必要がある。ここはモデルを変えないので一度きり。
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
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/sft_holdout.txt"
export PARC_SEED0=46   # ★ 既存の 42-45 と重ねない

echo "=== ベース seed46-49 収集開始 $(date '+%m/%d %H:%M:%S') ==="
PARC_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy" \
PARC_OUT=work/base_seed46 \
  ./venv/bin/python work/collect_dpo.py 4 40 \
  > work/sft_runs/base_seed46.log 2>&1
echo "=== ベース seed46-49 完了 $(date '+%m/%d %H:%M:%S') ==="
ls -1 work/base_seed46/*.npz 2>/dev/null | wc -l

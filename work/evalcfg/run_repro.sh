#!/bin/bash
# 同一重み・同一タスクで結果が再現するかを確かめる。
# eval7_soup と eval7_v5 で 1 手目から行動が違った原因の切り分け。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
export PARC_EVAL=1
export PARC_POLICY_URL=http://127.0.0.1:8210
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/repro_tasks.txt"
export PARC_SEED0=200
export PARC_OUT="work/repro_check"
echo "=== repro 開始 $(date +%H:%M:%S) ==="
./venv/bin/python work/collect_dpo.py 4 6
echo "=== repro 終了 $(date +%H:%M:%S) ==="

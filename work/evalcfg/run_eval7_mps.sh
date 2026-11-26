#!/bin/bash
# eval7（70タスク×4ep）を Mac の MPS で回す。事前登録の条件（seed0=200 の paired）に従う。
# ★ 設定は /tmp に置かないこと。2026-08-14 の再起動で消えて評価が 20/70 で中断した。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
OUT="${1:?出力名}"
export MUJOCO_GL=glfw        # macOS。egl は Linux 専用で RuntimeError になる
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
export PARC_EVAL=1
export PARC_POLICY_URL=http://127.0.0.1:8210
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/eval7_tasks.txt"
export PARC_SEED0=200
export PARC_OUT="work/$OUT"
echo "=== $OUT 開始 $(date +%H:%M:%S) ==="
./venv/bin/python work/collect_dpo.py 4 70
echo "=== $OUT 終了 $(date +%H:%M:%S) ==="

#!/bin/bash
# F16: OFT を教師にした収集（逆方向蒸留の教材 + 強弱表の精密化）。
# ★ PARC_POLICY_URL 経由なので CHUNK_EXEC は自動で 8。
#   このデータで π₀.₅ を学習するときは --boundary-stride 8 必須。
# ★ モデル同定: oft/model CRC(model-00001)=05433cc2
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
export PARC_POLICY_URL="http://127.0.0.1:8100"
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/f16_collect.txt"
export PARC_SEED0=42
export PARC_OUT=work/pool_oft
./venv/bin/python work/collect_dpo.py 4 821

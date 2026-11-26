#!/bin/bash
# F18: OFT 訪問状態への π₀.₅ 貼り替え（本走 782 ファイル ≒ 34h）。
# ★ 途中で止めても再開できる（出力済みファイルは飛ばす）。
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
export PARC_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy"
echo "=== DAgger 貼り替え開始 $(date '+%m/%d %H:%M:%S') ==="
./venv/bin/python work/relabel_dagger.py work/pool_dagger
echo "=== 完了 $(date '+%m/%d %H:%M:%S') ==="

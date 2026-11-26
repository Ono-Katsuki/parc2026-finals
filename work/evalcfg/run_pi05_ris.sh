#!/bin/bash
# π₀.₅ を Robot Initial States の10タスクで測り直す。
# 目的：8/5 に GCP で出た 57.5% が、いまのローカル eval7 でも再現するか。
# OFT-avg は同じ10タスクで 17.5%（work/eval7_soup）。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
export PARC_LIBERO="$HOME/dev/LIBERO-plus"
export PARC_TC="$HOME/dev/PARC2026_pre/work/evalcfg/tc.json"
export PARC_EVAL=1
unset PARC_POLICY_URL                      # ← ローカル方策として読む（HTTP を使わない）
export PARC_POLICY="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/policy"
export PARC_TASKS="$HOME/dev/PARC2026_pre/work/evalcfg/ris_tasks.txt"
export PARC_SEED0=200                      # eval7_soup と同一条件
export PARC_OUT="work/eval_pi05_ris"
# ★ HF 系はシェルで先に立てる。python 内で setenv しても huggingface_hub の
#   import 後では効かず、オンライン取得を試みて落ちる（2026-08-14 に踏んだ）。
HFC="$HOME/dev/PARC2026_pre/work/mps_pi05/model_weights/hf_cache"
export HF_HUB_CACHE="$HFC" HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "=== π₀.₅ / Robot Initial States 開始 $(date +%H:%M:%S) ==="
./venv/bin/python work/collect_dpo.py 4 10
echo "=== 終了 $(date +%H:%M:%S) ==="

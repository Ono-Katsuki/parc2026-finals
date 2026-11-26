#!/bin/zsh
# LIBERO-90 の照明(Light)が 0 本の 5 基タスクを埋める(2026-09-30、ユーザーの指示)。
#   原因: 追加再生(l90_replay_more)を 650/2,374 変種で止めたので、この 5 基タスクは照明の変種が一度も引かれていなかった(各 10 変種あり)。
#   出力は pool_l90_replay に足す(gap_chain が 12 タスクの後にこのプールごと HF_DATA2_USER へ上げ直して本数を照合する)。
#   RIS / lp_ol と並走する短い走行(200 試行)。gap_chain は replay_fast が止まるまで待つ。
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
say "開始: 照明が 0 本の 5 基タスク"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Light Conditions" --variants 8 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 \
  --only "$(paste -sd'|' work/evalcfg/l90_light_gap_bases.txt)" --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt \
  --skip-base work/evalcfg/l90_unsolvable_base.txt --out work/pool_l90_replay --workdir /tmp/replay_wd_l90light --seed 31 > work/logs/l90_light_topup_run.log 2>&1
say "L90_LIGHT_TOPUP_DONE $(tail -1 work/logs/l90_light_topup_run.log)"

#!/bin/zsh
# LIBERO-plus 40 基タスクの人手デモを 1mm 選別つきで摂動場面に再生し、未選別の pool_lp を置き換える(2026-09-29、ユーザーの指示)。
# pool_lp(Sylvest/libero_plus_lerobot の変換)は sim 状態が無く衝突を確かめられない。過去の人手再生では 5〜23% が 1mm 判定に掛かった。
# 1 基タスク = 40 変種(4 カテゴリ × 10)× 5 本、--demo-rotate で 50 デモを 4 周(各デモを別々の 4 場面で)。解けない基タスクと物差しの id は除外。
# LIBERO-90 の摂動場面の再生が終わってから走る(sim を同居させすぎない)。
#   nohup zsh work/lp_replay_chain.sh >> work/logs/lp_replay_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say "待機: LIBERO-90 の摂動場面の再生"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
while ps -axo command | grep -E "l90_replay_chai[n].sh|replay_fas[t].py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json --cats Clean" > /dev/null; do sleep 60; done
say "開始"
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json \
  --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
  --variants 40 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open \
  --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
  --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
  --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
  --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_hrep_lp --workdir /tmp/replay_wd_lp --seed 3 > work/logs/lp_replay.log 2>&1
tail -2 work/logs/lp_replay.log
say "LP_REPLAY_DONE $(ls work/pool_hrep_lp/*.npz 2>/dev/null | wc -l | tr -d ' ') ファイル"

#!/bin/zsh
# LIBERO-90 の摂動場面の再生の穴埋め(2026-09-29)。本走は MAGICK_HOME 無しで動きぶれ(Sensor Noise 1〜10)が 135 本失敗した。
# env_wrapper に既定値を入れたので、同じ引数で流し直せば出力済みの変種は飛ばされ、抜けた変種だけが回る。
#   nohup zsh work/l90_replay_topup.sh >> work/logs/l90_replay_topup.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say "待機: LIBERO-90 の摂動場面の再生の本走"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
while ps -axo command | grep -E "l90_replay_chai[n].sh|replay_fas[t].py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json --cats Clean" > /dev/null; do sleep 60; done
n0=$(ls work/pool_l90_replay/*.npz 2>/dev/null | wc -l | tr -d ' ')
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Clean|Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
  --variants 10 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open \
  --exclude work/evalcfg/l90r_cand.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_l90_replay --workdir /tmp/replay_wd_l90 --seed 1 > work/logs/l90_replay_topup_run.log 2>&1
tail -1 work/logs/l90_replay_topup_run.log
say "L90_TOPUP_DONE $n0 → $(ls work/pool_l90_replay/*.npz 2>/dev/null | wc -l | tr -d ' ') ファイル"

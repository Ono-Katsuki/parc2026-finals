#!/bin/zsh
# LIBERO-90 人手デモを T1/T2 型の摂動場面で再生して学習データにする(2026-09-29)。
# 取得・変換(l90_fetch_convert.sh)の完了を待ってから流す。RIS は開ループ再生できないので対象外、
# Objects Layout は変種が未作成。物差し l90r の候補 id と静止で壊れる基タスクは除外。
#   nohup zsh work/l90_replay_chain.sh >> work/logs/l90_replay_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say "待機: 人手デモの取得・変換"
# ★ grep -q は一致した時点で抜けて ps が SIGPIPE で落ち、pipefail 下ではパイプ全体が失敗扱い = 待たずに抜ける(09/29 に踏んだ)。
#   grep の出力を捨てる形にする。取得の完了と、先走って動いた再生の終了を待つ。
while ps -axo command | grep -E "l90_fetch_conver[t].sh|replay_fas[t].py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json --cats Clean" > /dev/null; do sleep 60; done
n=$(ls work/pool_human_l90/*.npz 2>/dev/null | wc -l | tr -d ' '); say "変換済み $n タスク"
[ "$n" -gt 0 ] || { say "★ 変換済みのデモが無い"; exit 1; }
# 1 基タスク = 10 変種(5 カテゴリ × 2)× 5 本、--demo-rotate で 50 デモを 1 回ずつ使う
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Clean|Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
  --variants 10 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open \
  --exclude work/evalcfg/l90r_cand.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_l90_replay --workdir /tmp/replay_wd_l90 --seed 1 > work/logs/l90_replay.log 2>&1
tail -2 work/logs/l90_replay.log
say "L90_REPLAY_DONE $(ls work/pool_l90_replay/*.npz 2>/dev/null | wc -l | tr -d ' ') ファイル"

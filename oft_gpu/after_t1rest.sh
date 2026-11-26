#!/bin/bash
# ★ 11/02 T1 の残り 1,330 課題の練習(dag_t1_roll.sh)→ 先生 v1(3 本)が終わったら、通しの手本 → 平滑化(dag_fill_chain.sh、ppds32〜)まで自動で。
#   記録 records/2026-10-30/r3x.md「詰めの DAgger」。ユーザーが寝ている間に止まらないように。
#   usage: setsid nohup bash ~/r3x/after_t1rest.sh >> ~/data/parc/after_t1rest.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; W=/work/dag_t1; K=${AFTER_PPDS:-32}
say() { echo "$(date '+%m/%d %H:%M') after_t1rest: $*"; }
say "待機: DAG_T1_ROLL_DONE"
until grep -q DAG_T1_ROLL_DONE "$P/dag_t1_roll.log" 2>/dev/null; do sleep 60; done
if [ ! -s "$W/fix_dag_t1_roll_rest.txt" ]; then say "直す候補が無い → おわり"; exit 0; fi
say "先生の課題 $(grep -c . "$W/fix_dag_t1_roll_rest.txt")・待機: 先生 3 本の終わり"
until [ "$(grep -l '=== 先生 v1' "$P"/r3tchr_dagt1_dag_t1_roll_rest_{0,1,2}.log 2>/dev/null | wc -l)" -ge 3 ]; do
  sleep 60
  # 先生の行がもう無いのに印が揃わない(落ちた)ときは、ある分で進む
  n=0; for p in /proc/[0-9]*; do case "$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)" in *teacher_v1.py*dagt1_dag_t1_roll_rest*) n=$((n + 1));; esac; done
  [ "$n" -eq 0 ] && [ -n "$(ls "$P/r3gen/dagt1_tchr_dag_t1_roll_rest" 2>/dev/null)" ] && { say "★ 先生の行が無いのに終わりの印が揃わない → ある分で進む"; break; }
done
say "先生の成功 $(ls "$P/r3gen/dagt1_tchr_dag_t1_roll_rest" 2>/dev/null | grep -c 'npz$') 本 → 通しの手本・平滑化(ppds$K〜)"
SM_PAR=${SM_PAR:-4} bash ~/r3x/dag_fill_chain.sh "dagt1_tchr_dag_t1_roll_rest:r3gen/dagt1_roll:dagt1_fill_rest:$K"
say "AFTER_T1REST_DONE"

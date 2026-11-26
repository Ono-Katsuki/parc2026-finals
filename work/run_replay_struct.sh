#!/bin/zsh
# 構造的家族(全モデル 0/4)の基タスクだけ、人手デモ全 50 本 × 全変種 × 1.0/1.5 倍で再生する(2026-09-12)。
#   nohup zsh work/run_replay_struct.sh > work/logs/replay_struct.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg
OUT=${OUT:-work/pool_fast_struct}
# suite → 基タスクの部分文字列
typeset -A ONLY
ONLY[spatial]="on_the_cookie_box|in_the_top_drawer"   # ramekin は人手でも閉じる瞬間に 3.5〜9.6mm 動く(6本×5条件 0/30)ので外す
ONLY[goal]="turn_on_the_stove|put_the_bowl_on_the_stove"
ONLY[libero_10]="moka|both"
for suite in spatial goal libero_10; do
  pool=work/pool_human_$suite; [ -d "$pool" ] || continue
  [ -f "$OUT/.done_$suite" ] && { echo "$(date '+%m/%d %H:%M') skip $suite (完了済み)"; continue; }
  # libero_10 は長いタスク(1 ファイル 80MB、538 変種で 77 時間・70GB)なので変種と本数を絞る
  if [ "$suite" = libero_10 ]; then V=${VAR_L10:-20}; P=${PER_L10:-30}; else V=${VAR:-40}; P=50; fi
  echo "$(date '+%m/%d %H:%M') == $suite [${ONLY[$suite]}] =="
  rm -rf /tmp/replay_struct_wd_$suite
  ./venv/bin/python work/replay_fast.py --pool "$pool" --tc work/evalcfg/tc.json --only "${ONLY[$suite]}" \
    --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
    --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
    --variants $V --speeds 1.0,1.5 --per-task $P --out "$OUT" --workdir /tmp/replay_struct_wd_$suite --seed 2 2>&1 | grep -E "^\[|DONE|Traceback|Error|変種なし|基タスク"
  touch "$OUT/.done_$suite"
done
echo "$(date '+%m/%d %H:%M') REPLAY_STRUCT_DONE $(ls $OUT/*.npz 2>/dev/null | wc -l) ファイル $(du -sh $OUT 2>/dev/null | cut -f1)"

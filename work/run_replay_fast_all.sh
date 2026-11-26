#!/bin/zsh
# 人手デモの摂動再生(1.0 open + 1.5 servo)を suite ごとに回す(2026-09-12)。
#   nohup zsh work/run_replay_fast_all.sh > work/logs/replay_fast_all.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg
OUT=${OUT:-work/pool_fast_t12}; SPEEDS=${SPEEDS:-1.0,1.5}; VAR=${VAR:-3}; PER=${PER:-10}
for suite in ${=SUITES:-spatial object goal libero_10}; do
  pool=work/pool_human_$suite; [ -d "$pool" ] || { echo "$(date '+%m/%d %H:%M') skip $suite (pool なし)"; continue; }
  echo "$(date '+%m/%d %H:%M') == $suite =="
  rm -rf /tmp/replay_fast_wd_$suite
  ./venv/bin/python work/replay_fast.py --pool "$pool" --tc work/evalcfg/tc.json \
    --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
    --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
    --variants $VAR --speeds $SPEEDS --per-task $PER --out "$OUT" --workdir /tmp/replay_fast_wd_$suite --seed 1 2>&1 | grep -E "^\[|DONE|Traceback|Error|変種なし"
done
echo "$(date '+%m/%d %H:%M') REPLAY_FAST_ALL_DONE $(ls $OUT/*.npz 2>/dev/null | wc -l) ファイル $(du -sh $OUT | cut -f1)"

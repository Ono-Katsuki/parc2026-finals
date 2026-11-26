#!/bin/zsh
# 教師プールを最高速で追従し直した蒸留データを作る(2026-09-12)。kick/preroll/ris 入りのエピソードは自動除外。
#   nohup zsh work/run_servo_teacher_all.sh > work/logs/servo_teacher_all.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg
OUT=${OUT:-work/pool_servo_t12}
for pool in ${=POOLS:-work/pool_oft work/pool_rp/pool_self_oft work/pool_rp/pool_rp_oft_objects work/pool_rp/pool_rp_pi_objects work/pool_pi05}; do
  [ -d "$pool" ] || continue
  tag=$(basename $pool); echo "$(date '+%m/%d %H:%M') == $pool =="
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -ge 10 ] || { echo "★ 空き ${free}GB。止める"; break; }
  rm -rf /tmp/servo_wd_$tag
  ./venv/bin/python work/servo_teacher.py --pool "$pool" --out "$OUT/$tag" --workdir /tmp/servo_wd_$tag \
    --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
    --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
    2>&1 | grep -E "^\[|DONE|Traceback|Error|対象"
done
echo "$(date '+%m/%d %H:%M') SERVO_TEACHER_ALL_DONE $(ls $OUT/*/*.npz 2>/dev/null | wc -l) ファイル $(du -sh $OUT 2>/dev/null | cut -f1)"

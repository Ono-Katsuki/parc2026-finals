#!/bin/zsh
# 10/04 夜: 先生 v0c(速さを R1 に合わせた版)を R1 の失敗(spatial・object)に一通り走らせる → DPO の組(R1 の状態で 先生 ≻ R1)と手本の材料。
# 3 本並列(sim 1 本 4.5GB)。終わりに TEACHER_FULL_DONE。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PARC_EVAL=0
V=(--which fail --n 99999 --mag-scale 1.5 --cont 1 --near 0.03 --floor 0.3 --tol-mid 0.04)
run() {  # run <tag> <pool> <family>
  ./venv/bin/python work/teacher/teacher_v0.py --pools work/$2 --family $3 --out work/teacher/full_$1 --workdir /tmp/teacher_wd_full_$1 $V > work/logs/teacher/full_$1.log 2>&1
}
( run t12_sp pool_mac_t12 spatial; run t12_ob pool_mac_t12 object; echo "WORKER_DONE A" >> work/logs/teacher/full.log ) &
( run rb_sp pool_mac_t12_rb spatial; run deep_sp pool_mac_t12_deep spatial; run deep_ob pool_mac_t12_deep object; echo "WORKER_DONE B" >> work/logs/teacher/full.log ) &
( run rb_ob pool_mac_t12_rb object; echo "WORKER_DONE C" >> work/logs/teacher/full.log ) &
wait
echo "TEACHER_FULL_DONE $(date '+%m/%d %H:%M')" >> work/logs/teacher/full.log

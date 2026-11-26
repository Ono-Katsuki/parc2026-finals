#!/bin/zsh
# 10/19 合成の組み合わせの先生 x パイロット 2(10 課題・他場面の借用あり × 1 回、見た目の変種なし)。環境は R2 の t3s3_run.sh と同じ
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 MAGICK_HOME=/opt/homebrew
nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_combo_pilot2 --exclude-bench /nonexistent --mech A --inits 1 \
  --init-dir work/t3_combo_pilot2_init --seed 4100 --out work/pool_t3combo_pilot2 > work/logs/teach_combo_pilot2.log 2>&1
echo "$(date '+%m/%d %H:%M') TEACH_PILOT_DONE $(grep '=== 先生' work/logs/teach_combo_pilot2.log)"

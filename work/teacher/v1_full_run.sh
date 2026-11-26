#!/bin/zsh
# 10/05 先生 v1 の本番(36 基タスク、R1 の失敗を各 40 本まで、back 15/35、4 並列)。出力 work/teacher/v1_full、ログ work/logs/tv1_full_<i>.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1
for i in 0 1 2 3; do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --per-base 40 --backs 15,35 \
    --shard $i/4 --seed 0 --out work/teacher/v1_full --workdir /tmp/tv1_full_wd > work/logs/tv1_full_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') V1_FULL_DONE" >> work/logs/tv1_full_done.log

#!/bin/zsh
# 10/05 先生 v1 の衝突だけの追加回(ユーザーの指示= 公式 T2 の失敗はほぼ全部「達成したのに衝突」)。
# 本番 v1_full の終了印を待ち、本番で試した (pool, file, ep) を除いて、R1 の衝突した失敗だけを基タスクごとに 60 本まで。候補デモは 20 本全部。
# 出力 work/teacher/v1_col、ログ work/logs/tv1_col_<i>.log、終了印 work/logs/tv1_col_done.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1
until grep -q V1_FULL_DONE work/logs/tv1_full_done.log 2>/dev/null; do sleep 60; done
n=$(ls work/teacher/v1_full/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
if [ "$n" != "4" ]; then echo "$(date '+%m/%d %H:%M') V1_COL_ABORT summary=$n" >> work/logs/tv1_col_done.log; exit 1; fi
for i in 0 1 2 3; do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --only-collided --exclude-from work/teacher/v1_full \
    --per-base 60 --backs 15,35 --max-cand 20 --shard $i/4 --seed 1 --out work/teacher/v1_col --workdir /tmp/tv1_col_wd > work/logs/tv1_col_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') V1_COL_DONE" >> work/logs/tv1_col_done.log

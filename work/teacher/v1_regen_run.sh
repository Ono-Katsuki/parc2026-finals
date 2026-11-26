#!/bin/zsh
# 10/05 夕 先生 v1 の作り直し(点検で見つけた 3 つの穴を直した版: 達成+衝突の引き継ぎ・区間のつなぎ目の飛び・プールをまたぐ同名)。
#   A) 衝突だけ(公式 T2 の失敗の型を優先): 基タスクごとに 60 本まで、引き継ぎは衝突の 25/50 step 前、人手デモの候補 20 本 → work/teacher/v1_col2
#   B) 全種類の本番: 基タスクごとに 40 本(A で試した本は除く)、back 15/35 → work/teacher/v1_full2
# ログ work/logs/tv1_{col2,full2}_<i>.log、終了印 work/logs/tv1_regen_done.log(A_DONE / B_DONE / 中断は *_ABORT)
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1
M=work/logs/tv1_regen_done.log
for i in 0 1 2 3; do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --only-collided --per-base 60 --backs 25,50 --max-cand 20 \
    --shard $i/4 --seed 1 --out work/teacher/v1_col2 --workdir /tmp/tv1_col2_wd > work/logs/tv1_col2_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_col2/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 4 ] || { echo "$(date '+%m/%d %H:%M') A_ABORT summary=$n" >> $M; exit 1; }
echo "$(date '+%m/%d %H:%M') A_DONE" >> $M
for i in 0 1 2 3; do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --exclude-from work/teacher/v1_col2 --per-base 40 --backs 15,35 \
    --shard $i/4 --seed 0 --out work/teacher/v1_full2 --workdir /tmp/tv1_full2_wd > work/logs/tv1_full2_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_full2/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 4 ] || { echo "$(date '+%m/%d %H:%M') B_ABORT summary=$n" >> $M; exit 1; }
echo "$(date '+%m/%d %H:%M') B_DONE" >> $M

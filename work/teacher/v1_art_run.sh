#!/bin/zsh
# 10/06 足りない分(ユーザーの指示): 関節のある 3 基タスク(上の引き出しの椀・SCENE4 下の引き出し・SCENE6 電子レンジのマグ)で、
# 再生が記録からずれて候補から落ちていた R1 の失敗を、手先のずれ 2cm まで許して先生に。衝突は Kintsugi 流、時間切れは back 15/35。既に試した本は除く。
# 出力 work/teacher/v1_art、終了印 work/logs/tv1_regen_done.log(ART_DONE / ART_ABORT)
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_ORDER=near TV1_TNOISE=0.05
M=work/logs/tv1_regen_done.log
echo "$(date '+%m/%d %H:%M') ART_START" >> $M
for i in 0 1 2 3; do
  ./venv/bin/python work/teacher/teacher_v1.py --stems "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet|KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer|KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave" \
    --allow-replay-mismatch --replay-tol 0.02 --kin --kin-scan 10,25,50,mid,dev --backs 15,35 --max-cand 20 \
    --exclude-from work/teacher/v1_col2,work/teacher/v1_full2,work/teacher/v1_kin,work/teacher/v1_kin2 --per-base 80 \
    --shard $i/4 --seed 5 --out work/teacher/v1_art --workdir /tmp/tv1_art_wd > work/logs/tv1_art_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_art/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 4 ] && echo "$(date '+%m/%d %H:%M') ART_DONE" >> $M || echo "$(date '+%m/%d %H:%M') ART_ABORT summary=$n" >> $M

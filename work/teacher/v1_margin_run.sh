#!/bin/zsh
# 10/07 未明 余裕を残す先生(ラストランの r2tmargin 用、ユーザーの指示)。
# 隙間の狭い 4 基タスク(cookie box 横・ramekin 横・plate と ramekin の間・SCENE6 マグ)の R1 の衝突から、
# 掴む前の軌道を障害物へ/から 8mm ずらしても通る候補を選び、無ければ障害物から 8/16mm 離した軌道を試す(teacher_v1.py の TV1_MARGIN)。
# 皿を押す(5 つ目)は R1 の衝突がクリームチーズを中央 62mm 押す大づかみな失敗(数 mm 型の判定は押すタスクで粗い)→ 対象外。
# r2tsel の t2 評価(pid 5919)が終わってから始める(sim を評価と同居させると両方 2 倍遅くなる)。終了印 work/logs/tv1_margin_done.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_ORDER=near TV1_TNOISE=0.05
export TV1_MARGIN="next_to_the_cookie_box=cookies_1;next_to_the_ramekin=glazed_rim_porcelain_ramekin_1;between_the_plate_and_the_ramekin=glazed_rim_porcelain_ramekin_1;LIVING_ROOM_SCENE6=red_coffee_mug_1"
M=work/logs/tv1_margin_done.log
while kill -0 5919 2>/dev/null; do sleep 60; done
echo "$(date '+%m/%d %H:%M') MARGIN_START" >> $M
for i in 0 1 2 3; do
  nice -n 10 ./venv/bin/python work/teacher/teacher_v1.py --stems "next_to_the_cookie_box|next_to_the_ramekin|between_the_plate_and_the_ramekin|LIVING_ROOM_SCENE6_put_the_white_mug" \
    --only-collided --per-base 45 --backs 15,25,35 --seed 7 --shard $i/4 --out work/teacher/v1_margin --workdir /tmp/tv1_margin_wd > work/logs/tv1_margin_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_margin/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 4 ] && echo "$(date '+%m/%d %H:%M') MARGIN_DONE" >> $M || echo "$(date '+%m/%d %H:%M') MARGIN_ABORT summary=$n" >> $M

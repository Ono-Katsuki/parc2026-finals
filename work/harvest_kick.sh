#!/bin/zsh
# 復帰入りの手続き採取(2026-09-07、ユーザーの指示)。harvest_soup.sh の完了後に:
#   r1/r2: soup、RIS 方式(関節角 ±0.15 / ±0.25 rad)+ 途中の押し(ラベルはサーボの意図)。r2 は把持揺らぎも
#   r3   : red mug / two mugs / book、RIS ±0.15 + 押し。時間切れ型の失敗に復帰を教える
cd ~/dev/PARC2026_pre
while pgrep -f "harvest_soup.sh|rh_official.py" > /dev/null; do sleep 60; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json
run() { TAG=$1; shift; echo "=== $TAG $(date '+%m/%d %H:%M') ==="; ./venv/bin/python work/rh_official.py --goal-jitter 0.5 --grasp-json $G --out work/pool_t3_kick_$TAG "$@" > work/rh_kick_$TAG.log 2>&1; grep -a "→ 成功" work/rh_kick_$TAG.log | cut -c1-80; }
run soup_r1 --tasks alphabet_soup --inits 25 --eps-per-init 24 --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 111
run soup_r2 --tasks alphabet_soup --inits 25 --eps-per-init 24 --jitter 0.04 --ris 0.25 --grasp-jitter 0.008 --kick 3,6,0.5 --seed 112
run other_r3 --tasks red_mug,two_mugs,yellow_book --inits 25 --eps-per-init 8 --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 113
echo "=== 復帰入り採取終了 $(date '+%m/%d %H:%M') ==="

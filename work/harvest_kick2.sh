#!/bin/zsh
# soup 以外(red mug / two mugs / book)の復帰入り採取を soup と同規模に(ユーザー指示 2026-09-07)。harvest_kick.sh(r1/r2/r3)の後に続ける
cd ~/dev/PARC2026_pre
while pgrep -f "harvest_kick.sh|rh_official.py" > /dev/null; do sleep 60; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json
run() { TAG=$1; shift; echo "=== $TAG $(date '+%m/%d %H:%M') ==="; ./venv/bin/python work/rh_official.py --goal-jitter 0.5 --grasp-json $G --out work/pool_t3_kick_$TAG "$@" > work/rh_kick_$TAG.log 2>&1; grep -a "→ 成功" work/rh_kick_$TAG.log | cut -c1-80; }
run other_r4 --tasks red_mug,two_mugs,yellow_book --inits 25 --eps-per-init 16 --jitter 0.03 --ris 0.15 --kick 2,6,0.5 --seed 114
run other_r5 --tasks red_mug,two_mugs,yellow_book --inits 25 --eps-per-init 16 --jitter 0.04 --ris 0.25 --kick 3,6,0.5 --seed 115
echo "=== soup 以外の復帰入り採取終了 $(date '+%m/%d %H:%M') ==="

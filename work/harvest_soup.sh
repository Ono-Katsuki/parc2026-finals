#!/bin/zsh
# alphabet soup だけを手続き採取で増やす(ユーザー指示 2026-09-07「Mac はスープのデータ合成」)。seed/jitter を変えて 2 本直列
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json
for S in "s1 0.03 55" "s2 0.04 66" "s3 0.05 77"; do
  set -- ${=S}; TAG=$1; J=$2; SEED=$3
  echo "=== soup_$TAG jitter=$J seed=$SEED $(date '+%m/%d %H:%M') ==="
  ./venv/bin/python work/rh_official.py --tasks alphabet_soup --inits 25 --eps-per-init 24 --jitter $J --goal-jitter 0.5 \
    --seed $SEED --out work/pool_t3_soup_$TAG --grasp-json $G > work/rh_soup_$TAG.log 2>&1
  tail -3 work/rh_soup_$TAG.log
done
echo "=== soup 採取終了 $(date '+%m/%d %H:%M') ==="

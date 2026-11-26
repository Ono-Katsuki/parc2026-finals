#!/bin/zsh
# 速いデモ(2026-09-08): T3 の失敗は全部 300 step 使い切りで、成功の中央値 258。デモ自体が 250〜280 step と上限すれすれなので、
#   速度倍率(--mag-scale)1.5 / 2.0 で 3 割短いデモを採る。行動分布ゲートは 0% のまま(smoke で確認)。25 配置 × 12 本 × 4 タスク × 2 倍率
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json
run() { TAG=$1; shift; echo "=== $TAG $(date '+%m/%d %H:%M') ==="; ./venv/bin/python work/rh_official.py --goal-jitter 0.5 --grasp-json $G --inits 25 --eps-per-init 12 --jitter 0.03 --out work/pool_t3_fast_$TAG "$@" > work/rh_fast_$TAG.log 2>&1; grep -a "→ 成功" work/rh_fast_$TAG.log | sed "s/飛び.*|z|>5/|z|>5/" | cut -c1-90; }
run m15 --mag-scale 1.5 --seed 301
run m20 --mag-scale 2.0 --seed 302
echo "=== 速いデモ採取終了 $(date '+%m/%d %H:%M') ==="

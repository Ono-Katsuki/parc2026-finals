#!/bin/zsh
# 量を稼ぐ採取: j03b 完走後に A(jitter 0.03, seed 11)、chain3 の評価が終わったら B(jitter 0.05, seed 22)。各 4タスク×25init×12 = 1,200 試行。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json
while kill -0 14817 2>/dev/null; do sleep 60; done
echo "=== j03b 終了 → 採取A 開始 $(date '+%m/%d %H:%M') ==="
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.03 --goal-jitter 0.5 --seed 11 --out work/pool_t3_official_v1a --grasp-json $G > work/rh_official_v1a.log 2>&1 &
A=$!
while pgrep -f "queue_chain3.sh|chain_pi_t3_human.sh" > /dev/null; do sleep 120; done
echo "=== chain3 終了 → 採取B 開始 $(date '+%m/%d %H:%M') ==="
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.05 --goal-jitter 0.5 --seed 22 --out work/pool_t3_official_v1b --grasp-json $G > work/rh_official_v1b.log 2>&1 &
B=$!
wait $A $B
echo "=== 採取A/B 終了 $(date '+%m/%d %H:%M') ==="
grep -h '"task"' work/rh_official_v1a.log work/rh_official_v1b.log | cut -c1-160

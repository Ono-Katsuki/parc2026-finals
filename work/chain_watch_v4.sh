#!/bin/zsh
# eval7(π₀.₅)完了を待ち、v4を配信して観察対象11エピソードを動画付きで再走する
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "collect_dpo" > /dev/null; do sleep 120; done
echo "eval7 終了 $(date '+%H:%M')"
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy
ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_v4/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_v4_server2.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
echo "server 起動 $(date '+%H:%M')"
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 0 --episodes 2 \
  --watch-file work/evalcfg/watch_tasks_v4.txt --video-dir work/watch_v4 \
  --out work/watch_v4/result.json > work/watch_v4.log 2>&1
kill $SRV 2>/dev/null
sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
echo "=== 観察走行 完了 $(date '+%H:%M') ==="

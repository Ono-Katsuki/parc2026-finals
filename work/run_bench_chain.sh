#!/bin/zsh
# 公式4タスクの対照が終わったら、生成ベンチ 34 タスクを続けて回す(1 サーバ 1 クライアント)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "対照(公式4)の終了を待つ"
while pgrep -f "eval_t3_policy[.]py" > /dev/null; do sleep 30; done
say "対照 完了"
grep -E "★ 成功|done が立った" work/logs/ctrl_official4.log
say "ベンチ 34 タスク × 2ep を開始"
venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_bench \
  --server-url http://localhost:8011 --limit 0 --episodes 2 --max-steps 300 \
  --out work/logs/bench_t3_45k.json > work/logs/bench_t3_45k.log 2>&1
say "BENCH_DONE"
grep -E "★ 成功|done が立った|step 使い切り" work/logs/bench_t3_45k.log

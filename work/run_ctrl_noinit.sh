#!/bin/zsh
# ★ 交絡の切り分け: 公式4タスクを **.pruned_init 無し**(bddl からサンプル)で回す。
#   我々のベンチと初期状態の作り方を揃えた条件。ここでも落ちるなら、
#   ベンチの 0 は「機構への非汎化」でなく「初期状態の作り方」で説明がつく。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "chunk 実行の終了を待つ"
while pgrep -f "run_bench_chunks[.]sh" > /dev/null; do sleep 60; done
say "chunk 完了 → 対照(init 無し)を開始"
venv/bin/python work/eval_t3_policy.py \
  --bddl-dir $HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3 \
  --server-url http://localhost:8011 --limit 0 --episodes 4 --max-steps 300 \
  --out work/logs/ctrl_noinit.json > work/logs/ctrl_noinit.log 2>&1
say "CTRL_NOINIT_DONE"
grep -E "★ 成功|done が立った|step 使い切り" work/logs/ctrl_noinit.log

#!/bin/zsh
# visloraチェーンの後に、v4 + グリッパ二値化(PARC_GRIP_SNAP)でholdoutを再測する
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "chain_train_vislora.sh" > /dev/null; do sleep 180; done
echo "=== v4+GRIP_SNAP 評価 $(date '+%H:%M') ==="
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy
ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_v4/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 PARC_GRIP_SNAP=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_snap_server.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 50 --episodes 2 \
  --out work/eval_t3v4snap_holdout.json > work/eval_t3v4snap_holdout.log 2>&1
kill $SRV 2>/dev/null
sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
grep "成功" work/eval_t3v4snap_holdout.log | tail -2
echo "=== GRIP_SNAP 評価完了 $(date '+%H:%M') ==="

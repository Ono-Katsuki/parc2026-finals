#!/bin/zsh
# v4観察走行の後に、素のv044でT3 holdout 50x2のベースラインを測る
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "chain_watch_v4.sh" > /dev/null; do sleep 120; done
echo "watch_v4 終了、v044ベースライン開始 $(date '+%H:%M')"
# この時点で policy は復元済みの v044 のはず。確認だけする
if [ -L finals_pi/model_weights/policy ]; then
  echo "★ policy がまだ symlink。復元されていない"; ls -la finals_pi/model_weights/; exit 1
fi
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_base_server.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
echo "server 起動 $(date '+%H:%M')"
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 50 --episodes 2 \
  --out work/eval_t3base_holdout.json > work/eval_t3base_holdout.log 2>&1
kill $SRV 2>/dev/null
grep "成功" work/eval_t3base_holdout.log | tail -2
echo "=== v044ベースライン 完了 $(date '+%H:%M') ==="

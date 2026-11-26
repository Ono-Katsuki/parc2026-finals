#!/bin/zsh
# 10/08 パイロット r2t3p 4.5k を「学習と同じ条件」(手本の多い 20 課題、終わりの状態そのまま、素の見た目)で 2 回ずつ。学べているかの確認
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3e_1008; PORT=8020
oft/venv/bin/python work/r2t3p4k_srv/policy_server.py --port $PORT > $OUT/srv_train.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 5; done
venv/bin/python work/eval_t3_policy.py --bddl-dir /tmp/t3train20 --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 \
    --max-steps 300 --train-cond --out $OUT/r2t3p4k_train.json > $OUT/r2t3p4k_train.log 2>&1
echo "$(date '+%m/%d %H:%M') pilot train-cond: $(grep -E '★ 成功|掴めた|触れた' $OUT/r2t3p4k_train.log | tr '\n' ' ')"
kill $SRV; echo TRAINEVAL_DONE

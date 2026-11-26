#!/bin/zsh
# 10/08 R1 の「同じ課題・初めて見る条件」をやり直す(03:56 の回は前のサーバが落ちきる前に繋いで切断された)。データ作り(NIGHT_DONE)の後に、別ポートで
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3e_1008; PORT=8019
until grep -q NIGHT_DONE work/logs/night_1008.log; do sleep 60; done
rm -f $OUT/r1_cond.json
oft/venv/bin/python work/f5rep27000_srv/policy_server.py --port $PORT > $OUT/srv_r1b.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 5; done
venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_bench --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 \
    --max-steps 300 --cond --out $OUT/r1_cond.json > $OUT/r1_cond.log 2>&1
echo "$(date '+%m/%d %H:%M') r1 cond: $(grep -E '★ 成功|掴めた' $OUT/r1_cond.log | tr '\n' ' ')"
kill $SRV
echo R1COND_DONE

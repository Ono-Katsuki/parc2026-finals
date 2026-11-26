#!/bin/zsh
# 10/08 厳しい cond(cond3): 学習済み 40 課題(pool_t3s)× 2 回、照明/背景+カメラ+ノイズを必ず全部 + 学習に使っていない種の公式風 init(work/t3_cond3_init, seed 951)。
#   R2 の T3 は LB で全員ほぼ 0 → 本番は摂動の重ね掛けと推測。パイロット r2t3p 4.5k → R1 の順(基準の掴み数)。box のラストランもこれで測る。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3e_1008; PORT=8023; mkdir -p $OUT
while pgrep -f "make_init_synth.py.*t3_cond3_init" >/dev/null; do sleep 30; done
echo "$(date '+%m/%d %H:%M') init: $(ls work/t3_cond3_init/*.pruned_init | wc -l | tr -d ' ') 課題"
for pair in r2t3p4k:work/r2t3p4k_srv r1:work/f5rep27000_srv; do
  name=${pair%%:*}; srv=${pair#*:}
  oft/venv/bin/python $srv/policy_server.py --port $PORT > $OUT/srv_cond3_$name.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 5; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --init-dir work/t3_cond3_init --meta work/t3_train/BENCH.json \
      --server-url http://127.0.0.1:$PORT --limit 0 --episodes 2 --max-steps 300 --cond-hard --cond-seed 951 \
      --out $OUT/${name}_cond3.json > $OUT/${name}_cond3.log 2>&1
  echo "$(date '+%m/%d %H:%M') $name cond3: $(grep -E '★ 成功|掴めた|触れた' $OUT/${name}_cond3.log | tr '\n' ' ')"
  kill $SRV; wait $SRV 2>/dev/null
done
echo COND3_DONE

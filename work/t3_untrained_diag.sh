#!/bin/zsh
# 10/18 T3 はなぜ本番で解けないか: 学習に入っていない T3 課題(t3_train 133 のうち未学習で不可能リスト外・合成 init あり 28 課題、work/t3_untrained28)で
#   今の T3 提出モデル(素のサーバ t3zip_srv。ノイズなしなら守り入りとビット一致)の失敗の仕方(近づけない / 掴めない / 置けない)を測る。
#   u28_plain: 摂動なし(素の見た目)+ 公式風 init  /  u28_hard: cond3 と同じ摂動 3 重ね + 公式風 init
#   比べる相手: 学習済み 40 課題の cond3(t3base: 成功 18/40、300 使い切り 22 のうち近づけない 11)
cd ~/dev/PARC2026_pre
PY=$PWD/oft/venv/bin/python; OUT=work/logs/t3gv
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
(cd $PWD/work/t3zip_srv && env -i HOME=$HOME PATH=/usr/bin:/bin $PY policy_server.py --port 8061 > $OLDPWD/$OUT/srv_u28.log 2>&1) &
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/health && break; sleep 5; done
SRV=$(lsof -ti tcp:8061 -sTCP:LISTEN | head -1); echo "$(date +%H:%M) server pid $SRV"
venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_untrained28 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
  --episodes 1 --max-steps 300 --init-dir work/t3_pool_init_synth --limit 0 --out $OUT/u28_plain.json > $OUT/u28_plain.log 2>&1
echo "$(date +%H:%M) done u28_plain $(grep 累計 $OUT/u28_plain.log | tail -1 | sed 's/.*累計/累計/')"
venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_untrained28 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
  --episodes 1 --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_pool_init_synth --limit 0 --out $OUT/u28_hard.json > $OUT/u28_hard.log 2>&1
echo "$(date +%H:%M) done u28_hard $(grep 累計 $OUT/u28_hard.log | tail -1 | sed 's/.*累計/累計/')"
kill $SRV
echo U28_DONE

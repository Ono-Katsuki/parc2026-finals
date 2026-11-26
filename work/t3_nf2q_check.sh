#!/bin/zsh
# 10/18 提出用(出力なし版 t3nf2q_srv)の最終確認: 素 6 と ノイズ 0.01 先頭 3 が v2(t3nf2_srv)の実行と全項目一致すること
cd ~/dev/PARC2026_pre
PY=$PWD/oft/venv/bin/python; OUT=work/logs/t3gv
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
(cd $PWD/work/t3nf2q_srv && env -i HOME=$HOME PATH=/usr/bin:/bin $PY policy_server.py --port 8061 > $OLDPWD/$OUT/srv_nf2q.log 2>&1) &
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/health && break; sleep 5; done
SRV=$(lsof -ti tcp:8061 -sTCP:LISTEN | head -1); echo "$(date +%H:%M) server pid $SRV"
run() { local name=$1 n=$2; shift 2
  env PARC_T3_STOP_AFTER=$n "$@" venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
    --episodes 1 --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0 --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "$(date +%H:%M) done $name $(grep 累計 $OUT/$name.log | tail -1 | sed 's/.*累計/累計/')"
}
run t3nf2q_clean6 6
run t3nf2q_obs010_3 3 PARC_T3_OBS_NOISE=0.01
kill $SRV
echo NF2Q_DONE

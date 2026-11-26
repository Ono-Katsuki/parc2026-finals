#!/bin/zsh
# 10/18 T3 の LB 0 の原因探し。(1) 提出 zip そのもの(work/t3zip_srv、重みは sha 照合済みの work/bake_t3 へのリンク)を
#   環境変数なし(env -i)で起動し、cond3 先頭 6 課題が 10/14 の t3base と全項目一致するか = 配線と決定性。
#   (2) 公式 rollout の観測ノイズ・行動ノイズ(pipeline/environment.py、T3 の値は配布で空)への感度を先頭 20 課題で。
cd ~/dev/PARC2026_pre
D=$PWD/work/t3zip_srv; PY=$PWD/oft/venv/bin/python
(cd $D && env -i HOME=$HOME PATH=/usr/bin:/bin $PY policy_server.py --port 8061 > $PWD/../logs/t3gv/srv_zip.log 2>&1) &
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/health && break; sleep 5; done
SRV=$(lsof -ti tcp:8061 -sTCP:LISTEN | head -1); echo "$(date +%H:%M) server pid $SRV"
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3gv
run() { local name=$1 n=$2; shift 2
  env PARC_T3_STOP_AFTER=$n "$@" venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
    --episodes 1 --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0 --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "$(date +%H:%M) done $name $(grep 累計 $OUT/$name.log | tail -1 | sed 's/.*累計/累計/')"
}
run t3zip_base6 6
run t3zip_obs010 20 PARC_T3_OBS_NOISE=0.01
run t3zip_obs003 20 PARC_T3_OBS_NOISE=0.003
run t3zip_act100 20 PARC_T3_ACT_NOISE=0.1
kill $SRV
echo T3NOISE_DONE

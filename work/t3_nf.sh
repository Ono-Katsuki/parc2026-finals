#!/bin/zsh
# 10/18 観測ノイズの守り(work/t3nf_srv = 提出 zip のサーバ + 検出したときだけ proprio を直近 8 step の直線の終点に)を測る。
#   nf_clean6: ノイズなし先頭 6 課題が t3base と全項目一致し、検出が一度も出ないこと(素では一切触れない設計の確認)
#   nf_obs010: 観測ノイズ 0.01 の先頭 20 課題(守りなし t3zip_obs010 は 6/20、素 10/20)
#   その後 守りなし/ありの 0.003、守りなしの行動ノイズ 0.1
cd ~/dev/PARC2026_pre
PY=$PWD/oft/venv/bin/python; OUT=work/logs/t3gv
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
SRV=""
start() { local d=$1 tag=$2
  [ -n "$SRV" ] && { kill $SRV; sleep 5; }
  (cd $PWD/work/$d && env -i HOME=$HOME PATH=/usr/bin:/bin $PY policy_server.py --port 8061 > $OLDPWD/$OUT/srv_$tag.log 2>&1) &
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/health && break; sleep 5; done
  SRV=$(lsof -ti tcp:8061 -sTCP:LISTEN | head -1); echo "$(date +%H:%M) server $d pid $SRV"
}
run() { local name=$1 n=$2; shift 2
  env PARC_T3_STOP_AFTER=$n "$@" venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
    --episodes 1 --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0 --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "$(date +%H:%M) done $name $(grep 累計 $OUT/$name.log | tail -1 | sed 's/.*累計/累計/')"
}
start t3nf_srv nf_a
run t3nf_clean6 6
echo "検出(素): $(grep -c 観測ノイズを検出 $OUT/srv_nf_a.log)"
run t3nf_obs010 20 PARC_T3_OBS_NOISE=0.01
echo "検出(0.01): $(grep -c 観測ノイズを検出 $OUT/srv_nf_a.log)"
run t3nf_obs003 20 PARC_T3_OBS_NOISE=0.003
start t3zip_srv zip_b
run t3zip_obs003 20 PARC_T3_OBS_NOISE=0.003
run t3zip_act100 20 PARC_T3_ACT_NOISE=0.1
kill $SRV
echo T3NF_DONE

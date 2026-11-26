#!/bin/zsh
# 10/18 守り v2(work/t3nf2_srv: グリッパは指令の切り替えから 14 step 以降の静止区間を最大 16 本平均)。v1(t3nf_srv)は 0.01 で 6→7/20・掴み 10→13
#   nf2_clean6: ノイズなし先頭 6 課題が t3base と全項目一致し、検出が一度も出ないこと
#   nf2_obs010: 観測ノイズ 0.01 の先頭 20 課題(守りなし 6/20、v1 7/20、素 10/20)
#   その後 守りなし: 画像だけノイズ 0.01(切り分け)・0.003・行動ノイズ 0.1 → 守りあり 0.003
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
start t3nf2_srv nf2_a
run t3nf2_clean6 6
echo "検出(素): $(grep -c 観測ノイズを検出 $OUT/srv_nf2_a.log)"
run t3nf2_obs010 20 PARC_T3_OBS_NOISE=0.01
echo "検出(0.01): $(grep -c 観測ノイズを検出 $OUT/srv_nf2_a.log)"
start t3zip_srv zip_b
run t3zip_img010 20 PARC_T3_OBS_NOISE=0.01 PARC_T3_NOISE_ONLY=image
run t3zip_obs003 20 PARC_T3_OBS_NOISE=0.003
run t3zip_act100 20 PARC_T3_ACT_NOISE=0.1
start t3nf2_srv nf2_c
run t3nf2_obs003 20 PARC_T3_OBS_NOISE=0.003
kill $SRV
echo T3NF2_DONE

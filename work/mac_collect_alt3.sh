#!/bin/zsh
# ★ alt2(2026-09-21): rb 版の収集器で物差し基タスク×同カテゴリの穴を埋める(出力 pool_mac_t12_rb / pool_mac_t12_pi_rb)。
# OFT 教師(f5rep 27k)と π 教師(finals_pi = 素の v044)を H 時間ずつ交互に回す(RAM 24GB で同居不可のため)(2026-09-12)。
#   nohup zsh work/mac_collect_alt.sh > work/logs/mac_collect_alt.log 2>&1 &   止める: kill $(cat work/mac_collect_alt3.pid); pkill -f "mac_collect_t1[2].sh"; pkill -f "collect_dp[o].py"
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
H=${H:-21600}; echo $$ > work/mac_collect_alt3.pid
# ★ 止め方: kill $(cat pid) だけでは sleep 中の trap が効かない。kill -9 と sleep 子も殺す
run_for() {  # $1=名前 残りは env
  local name=$1; shift
  say "== $name 開始($((H/3600))h)"
  env "$@" zsh work/mac_collect_t12_rb2.sh > work/logs/mac_collect_t12_$name.log 2>&1 &
  local pid=$!
  local t=0; while [ $t -lt $H ]; do kill -0 $pid 2>/dev/null || { say "★ $name の収集器が先に終了(ログ: work/logs/mac_collect_t12_$name.log)"; tail -3 work/logs/mac_collect_t12_$name.log; sleep 300; break; }; sleep 60; t=$((t+60)); done
  say "== $name 切替: 収集器を止める"
  pkill -TERM -f "collect_dp[o].py"; kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
  for i in {1..30}; do pgrep -f "policy_serve[r].py" > /dev/null || break; sleep 5; done
  pkill -f "policy_serve[r].py" 2>/dev/null; sleep 10
  say "== $name 停止 (プール $(ls work/pool_mac_t12*/*.npz 2>/dev/null | wc -l | tr -d ' ') 本)"
  # 切替の隙間に、新しく集まった本を最高速追従の短縮版にする(既存出力は飛ばす。サーバ停止中なので RAM は空いている)
  export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg
  for pool in work/pool_mac_t12 work/pool_mac_t12_pi work/pool_mac_t12_rb work/pool_mac_t12_pi_rb; do
    [ -d "$pool" ] || continue
    ./venv/bin/python work/servo_teacher.py --pool "$pool" --out "work/pool_servo_t12/$(basename $pool)" --workdir /tmp/servo_wd_$(basename $pool) \
      --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
      --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
      2>&1 | grep -E "DONE|Traceback" | tail -2
  done
}
trap 'pkill -TERM -f "collect_dp[o].py"; pkill -f "mac_collect_t1[2].sh"; pkill -f "policy_serve[r].py"; say "停止"; exit 0' TERM INT
while :; do
  run_for oft SRV=work/f5rep27000_srv SRV_PY=oft/venv/bin/python PORT=8450 POOL=work/pool_mac_t12_rb DEDUPE2=work/pool_mac_t12 PIDFILE=work/mac_collect_t12.pid SEED0=1200
  run_for pi  SRV=finals_pi SRV_PY=./venv/bin/python PORT=8451 POOL=work/pool_mac_t12_pi_rb DEDUPE2=work/pool_mac_t12_pi PIDFILE=work/mac_collect_t12_pi.pid SEED0=3200 \
              WAIT_PAT="train_sft_pi05|eval_t3_polic[y]|eval_pi_ckp[t]|f5rep27000_srv/policy_serve[r]"
done

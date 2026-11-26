#!/bin/zsh
# 10/02 指示の差し替えテスト(ユーザーの指示)。R1(f5rep 27k)で籠 10 場面(Background、seed0 1210、R1 が 4/4 成功済み)を
#   1) swap: 指示だけ「もう一方の手前の物を籠へ」に替えて 4 本ずつ(同じ seed・同じ配置)
#   2) ctrl: 元の指示で 1 本ずつ(ログの再現確認)
# 結果は work/lang_swap/{swap,ctrl}、集計は work/lang_swap/tally.py
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PY=./venv/bin/python; SRV_PY=oft/venv/bin/python; SRV=work/f5rep27000_srv; PORT=8450
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
echo $$ > work/lang_swap/run.pid
"$SRV_PY" "$SRV/policy_server.py" --port "$PORT" > work/logs/lang_swap_server.log 2>&1 &
SRVPID=$!
trap 'kill $SRVPID 2>/dev/null; say "停止"; exit 0' TERM INT
for i in {1..120}; do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 5; done
curl -s -o /dev/null "http://127.0.0.1:$PORT/health" || { say "★ サーバが立たない"; tail -5 work/logs/lang_swap_server.log; kill $SRVPID; exit 1; }
say "サーバ起動(pid $SRVPID)"
run() {  # $1 = 名前, $2 = ep 数, $3 = 指示表(空なら元の指示)
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_TC=work/evalcfg/tc.json \
      PARC_TASKS=work/lang_swap/tasks.txt PARC_TASKS_LENIENT=1 PARC_OUT="work/lang_swap/$1" PARC_SEED0=1210 PARC_MAX_STEPS=300 \
      PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV="work/lang_swap/t1_$1.csv" ${3:+PARC_INSTR_MAP=$3} \
      "$PY" work/collect_dpo.py "$2" 100000 > "work/logs/lang_swap_$1.log" 2>&1
  say "$1: $(grep -E '完了:|Traceback' work/logs/lang_swap_$1.log | tail -1)"
}
run swap 4 work/lang_swap/instr_map.json
run ctrl 1 ""
kill $SRVPID 2>/dev/null; say "終了"

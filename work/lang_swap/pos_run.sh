#!/bin/zsh
# 10/02 置き場所の入れ替えテスト(ユーザーの指示)。R1 で、指示はそのまま 2 つの物の xy を入れ替える。
#   goal 3 タスク × 4 本(R1 は言葉を読む場面)、籠 10 場面 × 2 本(対象 ↔ もう一方の手前の物)。前のテスト(run.sh)が終わるのを待ってから始める。
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
while kill -0 $(cat work/lang_swap/run.pid) 2>/dev/null; do sleep 20; done
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PY=./venv/bin/python; SRV_PY=oft/venv/bin/python; SRV=work/f5rep27000_srv; PORT=8450
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
echo $$ > work/lang_swap/pos_run.pid
"$SRV_PY" "$SRV/policy_server.py" --port "$PORT" > work/logs/lang_pos_server.log 2>&1 &
SRVPID=$!
trap 'kill $SRVPID 2>/dev/null; say "停止"; exit 0' TERM INT
for i in {1..120}; do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 5; done
curl -s -o /dev/null "http://127.0.0.1:$PORT/health" || { say "★ サーバが立たない"; kill $SRVPID; exit 1; }
say "サーバ起動"
run() {  # $1 名前, $2 タスク, $3 ep 数
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_TC=work/evalcfg/tc.json \
      PARC_TASKS="$2" PARC_TASKS_LENIENT=1 PARC_OUT="work/lang_swap/$1" PARC_SEED0=1210 PARC_MAX_STEPS=300 \
      PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV="work/lang_swap/t1_$1.csv" PARC_POS_SWAP=work/lang_swap/pos_map.json \
      "$PY" work/collect_dpo.py "$3" 100000 > "work/logs/lang_$1.log" 2>&1
  say "$1: $(grep -E '完了:|Traceback' work/logs/lang_$1.log | tail -1)"
}
run pos_goal work/lang_swap/pos_goal.txt 4
run pos_basket work/lang_swap/tasks.txt 2
kill $SRVPID 2>/dev/null; say "終了"

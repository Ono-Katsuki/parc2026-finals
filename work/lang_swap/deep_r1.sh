#!/bin/zsh
# 10/02 夜(ユーザーの指示): R1 の深掘り収集。成否が分かれたタスク(T2 優先、Objects Layout と誰も解けない基タスクは除く)120 個を
#   別の配置(init 4〜11)で 8 本ずつ。② 当たる予測と ③ 触れずに達成 vs 触れて 0 点 の対比を増やす。夜の後処理(night_finish)が終わってから
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
until grep -q -E "NIGHT_FINISH_DONE|★" work/logs/night_finish.log 2>/dev/null; do sleep 120; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
SRV=work/f5rep27000_srv; PORT=8450
oft/venv/bin/python "$SRV/policy_server.py" --port $PORT > work/logs/deep_r1_server.log 2>&1 &
SRVPID=$!; echo $$ > work/lang_swap/deep_r1.pid
trap 'kill $SRVPID 2>/dev/null; say "停止"; exit 0' TERM INT
for i in {1..120}; do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 5; done
say "R1 の深掘り収集 開始(サーバ pid $SRVPID)"
env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_TC=work/evalcfg/tc.json \
    PARC_TASKS=work/evalcfg/deep_r1_tasks.txt PARC_TASKS_LENIENT=1 PARC_OUT=work/pool_mac_t12_deep \
    PARC_INIT_OFF=4 PARC_SUFFIX=_d4 PARC_SEED0=1604 PARC_MAX_STEPS=300 \
    PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV=work/t1csv/deep_r1.csv \
    ./venv/bin/python work/collect_dpo.py 8 100000 > work/logs/deep_r1_collect.log 2>&1
say "R1 の深掘り収集 終了: $(grep '完了:' work/logs/deep_r1_collect.log | tail -1)"
kill $SRVPID 2>/dev/null

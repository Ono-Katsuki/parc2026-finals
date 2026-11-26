#!/bin/zsh
# 10/04 安全フィルタの上限の測り直し: (a) 影(先読みのみ)で quick が R1 の基準とビット一致するか → (b) 一致したら本物を quick → t2
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
SRV=work/f5rep27000_srv; PORT=8017
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ $PORT が居ない"; exit 1; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
ev() {  # ev <名前> <タスクの一覧> <タスク数> <PARC_ORACLE_AVOID>
  env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=$2 PARC_OUT=work/eval_oracle/$1 PARC_MODEL_PATH=$SRV/model_weights/policy \
      PARC_T1_TASKS_CSV=work/t1csv/oracle_$1.csv PARC_ORACLE_AVOID=$4 \
      ./venv/bin/python work/collect_dpo.py 4 $3 > work/logs/oracle_$1.log 2>&1
  say "  $1: $(grep '完了:' work/logs/oracle_$1.log | tail -1)"
}
say "(a) 影 quick"
ev shadow_quick work/evalcfg/oracle_quick.txt 2 2
./venv/bin/python work/lang_swap/oracle_cmp.py shadow_quick || { say "★ 影が基準と一致しない → 本物は回さない"; say "ORACLEFIX_DONE"; exit 2; }
say "(b) 本物 quick2"
ev quick2 work/evalcfg/oracle_quick.txt 2 1
./venv/bin/python work/lang_swap/oracle_cmp.py quick2
say "(c) 本物 t2v2"
ev t2v2 work/evalcfg/t2_tasks.txt 40 1
./venv/bin/python work/lang_swap/oracle_cmp.py t2v2
say "ORACLEFIX_DONE"

#!/bin/zsh
# 10/04 予測の平均化(TE)を Mac で: 安全フィルタの測定が終わるのを待つ → R1 のサーバ(8017)を止める →
# TE サーバ(PARC_TE_K=$TEK)を 8018 で → 1 タスクの試し → t2 160 本 → Mac の素の R1(plain_t2)と対応比較
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
TEK=${TEK:-2}; NAME=te_k${TEK}_t2; PORT=8018
until grep -q ORACLEFIX_DONE work/logs/oracle_fix_1004b.log; do sleep 60; done
say "安全フィルタの測定が終わった: $(grep -E '^t2v2' work/logs/oracle_fix_1004b.log | tail -1)"
for p in $(lsof -ti tcp:8017 2>/dev/null); do kill $p; done; sleep 10
say "TE サーバ(K=$TEK)起動"
env PARC_TE_K=$TEK oft/venv/bin/python work/te_srv/policy_server.py --port $PORT > work/logs/srv_te_k$TEK.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ TE サーバが起きない: $(tail -3 work/logs/srv_te_k$TEK.log)"; exit 1; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
ev() {  # ev <名前> <タスクの一覧> <タスク数> <エピソード数>
  env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=$2 PARC_OUT=work/eval_te/$1 PARC_MODEL_PATH=work/f5rep27000_srv/model_weights/policy \
      PARC_T1_TASKS_CSV=work/t1csv/te_$1.csv \
      ./venv/bin/python work/collect_dpo.py $4 $3 > work/logs/te_$1.log 2>&1
  say "  $1: $(grep '完了:' work/logs/te_$1.log | tail -1)"
}
say "(1) 試し: quick の 1 タスク目 × 1 本"
head -1 work/evalcfg/oracle_quick.txt > /tmp/te_smoke.txt
ev smoke_k$TEK /tmp/te_smoke.txt 1 1
grep -E "ep0|Traceback|Error" work/logs/te_smoke_k$TEK.log | tail -3
say "(2) t2 160 本"
ev $NAME work/evalcfg/t2_tasks.txt 40 4
./venv/bin/python work/lang_swap/te_cmp.py $NAME
kill $SP 2>/dev/null
say "TE_DONE"

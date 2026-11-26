#!/bin/zsh
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus:$PWD PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
run() {  # run <名前> <サーバの環境変数...>
  local name=$1; shift
  env "$@" oft/venv/bin/python work/te_srv/policy_server.py --port 8051 > work/logs/te_srv_$name.log 2>&1 &
  local SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8051/ && break; sleep 5; done
  rm -rf work/eval_te_$name
  PARC_REC_JOINT=1 PARC_POLICY_URL=http://127.0.0.1:8051 PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
    PARC_TC=$PWD/work/evalcfg/tc.json PARC_TASKS=$TF PARC_OUT=work/eval_te_$name PARC_MODEL_PATH=$PWD/work/te_srv \
    PARC_T1_TASKS_CSV=/tmp/t1csv_te.csv venv/bin/python work/collect_dpo.py 1 20 > work/logs/te_$name.log 2>&1
  kill $SRV; wait $SRV 2>/dev/null; echo "$(date +%H:%M) done $name"
}



TF=/tmp/te_tasks.txt run te2 PARC_TE_K=2 PARC_TE_M=0.01 PARC_ROT_EMA=0.5
TF=/tmp/te_tasks_t2.txt run t2base PARC_TE_K=0
TF=/tmp/te_tasks_t2.txt run t2te1 PARC_TE_K=1 PARC_TE_M=0.01 PARC_ROT_EMA=0.5
echo TE_AB2_DONE

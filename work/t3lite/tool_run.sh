#!/bin/zsh
# usage: tool_run.sh <tag> <hand の引数...> : u40 を本当の位置 + 道具の手で
cd ~/dev/PARC2026_pre; tag=$1; shift; D=work/t3lite/tool_$tag; mkdir -p $D
./venv/bin/python work/t3lite/tool_hand.py --port ${TOOL_PORT:-8720} "$@" > $D/srv.log 2>&1 & SP=$!; sleep 3
PARC_ORACLE_GOAL=1 PARC_ORACLE_FULL=1 PARC_T3_TRACE=$D/trace.jsonl PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:${TOOL_PORT:-8720} --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $D/u40.json > $D/eval.log 2>&1
kill $SP; grep -E "累計" $D/eval.log | tail -1; tail -6 $D/eval.log; echo TOOL_DONE

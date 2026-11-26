#!/bin/zsh
# 配置ずらし評価(2026-09-28): f5rep27000 を t1_ruler の 20 タスクで init 0〜3 と 20〜23 の 2 条件、4 ep ずつ。
set -uo pipefail; cd ~/dev/PARC2026_pre
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PY=./venv/bin/python
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say() { echo "$(date '+%m/%d %H:%M') $*"; }
oft/venv/bin/python work/f5rep27000_srv/policy_server.py --port 8450 > work/logs/initoff_server.log 2>&1 &
SRVPID=$!; trap 'kill $SRVPID 2>/dev/null; exit 0' TERM INT
for i in {1..120}; do curl -s -o /dev/null http://127.0.0.1:8450/health && break; sleep 5; done
say "server up"
for off in 0 20; do
  say "== init_off=$off"
  env PARC_POLICY_URL=http://127.0.0.1:8450 PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_INIT_OFF=$off \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/evalcfg/t1_initoff_probe.txt PARC_TASKS_LENIENT=1 \
      PARC_OUT=work/eval_initoff_$off PARC_MODEL_PATH=work/f5rep27000_srv/model_weights/policy PARC_T1_TASKS_CSV=work/t1csv/initoff_probe.csv \
      "$PY" work/collect_dpo.py 4 20 > work/logs/initoff_collect_$off.log 2>&1
  grep -E "完了:|Traceback" work/logs/initoff_collect_$off.log | tail -2
done
kill $SRVPID 2>/dev/null; say "done"

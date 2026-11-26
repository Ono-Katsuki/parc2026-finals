#!/bin/zsh
# ★ 11/03 上限の試し(q25goalOR)で 5cm 以内まで寄った 12 回を動画+毎手の記録で再生(掴めない理由を見る)
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
D=work/t3lite/grasp_diag; mkdir -p $D; rm -f $D/trace.jsonl
./venv/bin/python oft_gpu/t3lite.py serve --out work/t3lite/out --head head_q25goal.pt --port 8677 --instr-fix work/evalcfg/r3_instr_fix.json > $D/srv.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8677/health && break; sleep 5; done
PARC_ORACLE_GOAL=1 PARC_T3_TRACE=$D/trace.jsonl ./venv/bin/python work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8677 --max-steps 300 --limit 0 \
  --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --watch-file work/t3lite/grasp_watch.txt --video-dir $D/video --out $D/res.json > $D/eval.log 2>&1
kill $SP; echo GRASP_DIAG_DONE

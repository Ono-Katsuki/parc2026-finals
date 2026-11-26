#!/bin/zsh
# ★ 11/09 提出サーバ 3/80 vs mini4 7/80 の差の調査: 写しのサーバ(policy_server_dbg.py)で Qwen の答えを記録し ground8 と比べる。u40_0 だけ
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; O=$HOME/dev/PARC2026_pre/work/t3lite/mini10
while [ -f $L ]; do sleep 30; done; echo "srvdbg $$" > $L
rm -f $O/srvdbg_priors.jsonl
cd work/t3sub; env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server_dbg.py --port 8731 > $O/srvdbg.log 2>&1 & SP=$!; cd ../..
for t in $(seq 60); do curl -sf -m 2 http://127.0.0.1:8731/health > /dev/null 2>&1 && break; sleep 10; done
PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i ./venv/bin/python work/eval_t3_policy.py --server-url http://127.0.0.1:8731 --bddl-dir work/t3sub/u40_0 --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/srvdbg_0.json > $O/srvdbg_0.out 2>&1
kill $SP; rm -f $L; wc -l < $O/srvdbg_priors.jsonl; echo SRVDBG_DONE

#!/bin/zsh
# ★ 11/11 ベンチ外 66 課題 × 2(ホーム始まり)を、感じ取った位置を毎 step 書く測定用の包み(dbg_server.py)で通す。提出サーバ work/t3sub_q そのもの + 記録だけ
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; O=$PWD/work/t3lite/dbg_gtrh
while [ -f $L ]; do sleep 30; done; echo "alldbg $$" > $L; trap 'rm -f $L' EXIT
rm -f $O/sense.jsonl $O/trace.jsonl
cd work/t3sub_q; env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python ../t3lite/dbg_server.py --port 8791 --dbg $O/sense.jsonl > $O/srv.log 2>&1 < /dev/null & SP=$!; cd ../..
for i in {1..90}; do curl -s -o /dev/null http://127.0.0.1:8791/health && break; sleep 5; done
env MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PARC_T3_TRACE=$O/trace.jsonl caffeinate -i venv/bin/python work/eval_t3_policy.py --server-url http://127.0.0.1:8791 --bddl-dir work/t3lite/gtrh_bddl --init-dir work/t3_gtr_init_h --limit 0 --episodes 2 --max-steps 300 --out $O/e2e.json > $O/e2e.log 2>&1 < /dev/null
kill $SP; echo ALLDBG_DONE >> $O/e2e.log

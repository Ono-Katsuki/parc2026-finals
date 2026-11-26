#!/bin/zsh
# ★ 11/11 ベンチ外(e2eg)で「持ち上げたのに不成功」25 本を提出サーバで取り直し、毎 step の手先・物・指を記録(置けない理由の内訳)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini24; O=$HOME/dev/PARC2026_pre/$D
until grep -qE "SMQ_DONE|停止|Traceback" work/t3lite/smq.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "lq $$" > $L
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
$PY -c "
import json
R=sum((json.load(open(f'$O/e2eg_{k}.json')) for k in range(3)),[])
W=[r for r in R if r['obj_lift_max']>.03 and not (r['done'] and not r['collided'])]
open('$O/lq_watch.txt','w').write(''.join(f\"{r['task']}\t{r['ep']}\n\" for r in W)); print('観察', len(W))"
rm -f $O/lq_trace_0.jsonl $O/lq_trace_1.jsonl $O/lq_trace_2.jsonl
cd work/t3sub_q; for k in 0 1 2; do p=$((8771+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvl_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8771+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
echo "起動 $n/3"; [ $n = 3 ] || { echo "サーバが起動せず停止"; exit 1; }
P=(); for k in 0 1 2; do env PARC_T3_TRACE=$O/lq_trace_$k.jsonl PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/gtr_$k --init-dir work/t3_gtr_init_e --limit 0 --episodes 2 --max-steps 300 --watch-file $O/lq_watch.txt --out $O/lq_$k.json > $O/lq_$k.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
echo LQ_DONE

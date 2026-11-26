#!/bin/zsh
# ★ 11/11 LB 0.051(8 本中 2 本 done)= 成功 1 本あたりの滑らかさ係数が 0.2〜0.41 と低い → 提出サーバで成功した本の軌跡を取り、採点の 9 項目を出す
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini24; O=$HOME/dev/PARC2026_pre/$D
until grep -qE "E2EG_DONE|停止" work/t3lite/e2eg.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "smq $$" > $L
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
$PY -c "
import json
R=sum((json.load(open(f'$O/e2eq_{k}.json')) for k in range(3)),[])
open('$O/smq_watch.txt','w').write(''.join(f\"{r['task']}\t{r['ep']}\n\" for r in R if r['done']))
print('観察', sum(r['done'] for r in R))"
rm -rf $O/smq_traj
cd work/t3sub_q; for k in 0 1 2; do p=$((8761+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvs_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8761+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
echo "起動 $n/3"; [ $n = 3 ] || { echo "サーバが起動せず停止"; exit 1; }
P=(); for k in 0 1 2; do env PARC_T3_TRAJ=$O/smq_traj PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8761+k)) --bddl-dir work/t3sub/u40_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --watch-file $O/smq_watch.txt --out $O/smq_$k.json > $O/smq_$k.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done
$PY work/t3lite/smq_metrics.py $O/smq_traj
echo SMQ_DONE

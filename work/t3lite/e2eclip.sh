#!/bin/zsh
# ★ 11/09 提出サーバ(work/t3sub/policy_server.py に dref4 4cm 留めを固定値で追加、元は .bak_h5)を env -i で 3 本立てて u40 通し。元の提出版は 3/80
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; O=$HOME/dev/PARC2026_pre/work/t3lite/mini10
until grep -qE "HEADCLIP_DONE|停止" work/t3lite/headclip.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "e2eclip $$" > $L
cleanup() { pkill -f "policy_server.py --port 87[12]" || true; rm -f $L; }; trap cleanup EXIT
cd work/t3sub; for k in 0 1 2; do p=$((8721+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvclip_$p.log 2>&1 & done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8721+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
echo "起動 $n/3"; [ $n = 3 ] || { echo "サーバが起動せず停止"; exit 1; }
for k in 0 1 2; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8721+k)) --bddl-dir work/t3sub/u40_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/e2eclip_$k.json > $O/e2eclip_$k.log 2>&1 & done; wait
$PY -c "
import json
R=sum((json.load(open(f'$O/e2eclip_{k}.json')) for k in range(3)),[])
ok=[r for r in R if r['done'] and not r['collided']]
print('提出サーバ + 4cm 留め: 成功',len(ok),'/',len(R),'持ち上げ',sum(r['obj_lift_max']>.03 for r in R))
for r in ok: print(' ',r['task'][:70],r['ep'])
assert len(R)==80, len(R)"
grep -h "^\[" $O/srvclip_*.log | grep -v "POST\|GET" | sort | uniq -c | head -5
echo E2ECLIP_DONE

#!/bin/zsh
# ★ 11/09 物差しを提出サーバ(env -i)に切り替え。BOW 0 で学んだ頭を順に model_weights/head.pt へ入れて u40 通し、ep0/ep1 別に数える。最後は head_9 に戻す
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; O=$HOME/dev/PARC2026_pre/work/t3lite/mini10; W=work/t3sub/model_weights/head.pt
while [ -f $L ]; do sleep 30; done; echo "e2eheads $$" > $L
cleanup() { pkill -f "policy_server.py --port 874" || true; cp work/t3lite/mini12/head_9.pt $W; rm -f $L; }; trap cleanup EXIT
for h in mini11/head_bz5 mini12/head_8 mini11/head_bz7; do
  tag=${h:t}; cp work/t3lite/$h.pt $W
  cd work/t3sub; S=(); for k in 0 1 2; do env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $((8741+k)) > $O/srvh_${tag}_$k.log 2>&1 & S+=($!); done; cd ../..
  for t in $(seq 60); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8741+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
  [ $n = 3 ] || { echo "サーバが起動せず停止 $tag"; exit 1; }
  P=(); for k in 0 1 2; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8741+k)) --bddl-dir work/t3sub/u40_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/e2eh_${tag}_$k.json > $O/e2eh_${tag}_$k.log 2>&1 & P+=($!); done; wait $P
  kill $S; sleep 5
  $PY -c "
import json
R=sum((json.load(open(f'$O/e2eh_${tag}_{k}.json')) for k in range(3)),[]); ok=lambda r: r['done'] and not r['collided']
assert len(R)==80, len(R)
print('$tag 提出サーバ: 全',sum(map(ok,R)),'/80 ep0',sum(ok(r) for r in R if r['ep']==0),'/40 ep1',sum(ok(r) for r in R if r['ep']==1),'/40 持ち上げ',sum(r['obj_lift_max']>.03 for r in R))"
done
echo E2EHEADS_DONE

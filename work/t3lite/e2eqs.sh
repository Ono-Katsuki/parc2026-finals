#!/bin/zsh
# 11/14 提出の形のサーバ 1 つ(env なし起動)+ 公式 rollout の通し評価。usage: e2eq.sh <名前> <SUB> <bddl の置き場> <init の置き場> <試行数> <ポート>  出力 fxh/<名前>.json/.log  印 E2EQ_DONE
cd ~/dev/PARC2026_pre || exit 1; T=$1; SUB=$2; BD=$3; ID=$4; N=$5; PT=$6; S=$HOME/dev/PARC2026_pre/work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd $SUB; env -i HOME=$HOME PATH=/usr/bin:/bin ${=XENV} ../../venv/bin/python policy_server.py --port $PT > $S/fxh/$T.srv 2>&1 < /dev/null & SP=$!; cd ~/dev/PARC2026_pre
trap "kill $SP 2>/dev/null" EXIT
ok=0; for t in $(seq 60); do curl -sf -m 2 http://127.0.0.1:$PT/health > /dev/null 2>&1 && { ok=1; break; }; sleep 10; done; [ $ok = 1 ] || { echo "サーバが起動せず停止"; exit 1; }
caffeinate -i ./venv/bin/python work/eval_t3_policy.py --server-url http://127.0.0.1:$PT --bddl-dir $BD --init-dir $ID --limit 0 --episodes $N --max-steps ${MAXS:-300} ${=EXTRA} --out $S/fxh/$T.json > $S/fxh/$T.log 2>&1 < /dev/null
./venv/bin/python -c "
import json,collections
R=json.load(open('$S/fxh/$T.json')); R=R if isinstance(R,list) else R.get('rows',R.get('episodes',R))
C=collections.defaultdict(lambda:[0,0,0,0])
for r in R:
    c=C[r['task'][:50]]; c[0]+=1; c[1]+=bool(r['done']); c[2]+=bool(r['done'] and not r['collided']); c[3]+=r['steps']
for k,c in C.items(): print(f'{k:50s} n {c[0]} done {c[1]} 成功 {c[2]} 平均step {c[3]/c[0]:.0f}')
print('合計 成功',sum(c[2] for c in C.values()),'/',sum(c[0] for c in C.values()))"
echo "$(date +%H:%M) E2EQ_DONE"

#!/bin/bash
# ★ 11/20 19:10 podrun3t.sh の「聞き直しあり」版(Pod)。測定の旗 T3_NOFIRE・T3_SHARE を渡さない = 学んだ「終わり」が立てば 4 本目の Qwen(qwen_req)に聞き直す。
#   Qwen を 4 本読むので 1 本 7.7GB → 1 条件(2 シャード)ずつ。ほかの通しと重ねない。podrun3t.sh は走っている台本が使うので触らず、写しを作る。
#   usage: podrun3d.sh <名前> <課題の置き場> <init の置き場> <試行数> <ポート> [追加の引数...]   出力 /root/sim/out/<名前>.json/.log/.srv/.xlog  印 PODRUN_DONE
SUB=${SUB:-work/t3sub_s6q_ft23b_kzd}; T=$1; BD=$2; ID=$3; N=$4; PT=$5; shift 5
cd /root/sim/pre || exit 1; mkdir -p /root/sim/out; PY=/root/simenv/bin/python; OUT=/root/sim/out
export PYTHONPATH=/root/sim/LIBERO-plus PARC_LIBERO=/root/sim/LIBERO-plus PARC_FIN=/root/sim/PARC2026_final MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HOME=/workspace/hf
[ -d $SUB/model_weights/qwen_req ] || { echo "★ qwen_req が無い $SUB"; exit 1; }
( cd $SUB && env -i HOME=/root PATH=/usr/bin:/bin T3_XLOG=$OUT/$T.xlog $PY policy_server.py --port $PT > $OUT/$T.srv 2>&1 < /dev/null ) &
ok=0; for t in $(seq 80); do curl -sf -m 2 http://127.0.0.1:$PT/health > /dev/null 2>&1 && { ok=1; break; }; sleep 5; done; [ $ok = 1 ] || { echo "サーバが起動せず停止"; tail -5 $OUT/$T.srv; exit 1; }
PARC_T3_TRAJ=$OUT/${T}_tj PARC_T3_GT_DUMP=$OUT/${T}_gt $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$PT --bddl-dir $BD --init-dir $ID --limit 0 --episodes $N --max-steps 300 "$@" --out $OUT/$T.json > $OUT/$T.log 2>&1 < /dev/null
pkill -f "policy_server.py --port $PT"
$PY - <<PY
import json,collections
R=json.load(open('$OUT/$T.json')); R=R if isinstance(R,list) else R.get('rows',R.get('episodes',R))
C=collections.defaultdict(lambda:[0,0,0,0])
for r in R:
    c=C[r['task'][:50]]; c[0]+=1; c[1]+=bool(r['done']); c[2]+=bool(r['done'] and not r['collided']); c[3]+=r['steps']
for k,c in C.items(): print(f'{k:50s} n {c[0]} done {c[1]} 成功 {c[2]} 平均step {c[3]/c[0]:.0f}')
print('合計 成功',sum(c[2] for c in C.values()),'/',sum(c[0] for c in C.values()),'done',sum(c[1] for c in C.values()))
PY
echo "$(date +%H:%M) PODRUN_DONE $T"

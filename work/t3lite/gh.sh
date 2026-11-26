#!/bin/zsh
# ★ 11/11 ベンチ外をホーム始まりの init で測り直す。従来の init(順方向の終わり + ずらし)はロボットも終わりの姿勢のまま = 手が物に掛かった所から始まっていた(公式は q = ホーム)
#  1) init を作り直す(work/t3_gtr_init_h、種 900001・900002) 2) 本当の位置の先生(回転なし・縁つまみ) 3) 提出サーバ(env -i、毎 step の記録つき)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini24; O=$HOME/dev/PARC2026_pre/$D; I=work/t3_gtr_init_h
while [ -f $L ]; do sleep 30; done; echo "gh $$" > $L
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
mkdir -p $I; P=(); for k in 0 1 2; do env SHARD=$k/3 $PY $S/dump_gtr_init.py $I > $S/gh_dump_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
n=$(ls $I | grep -c pruned_init); echo "$(date '+%H:%M') ホーム始まりの init $n 課題"; [ $n -ge 60 ] || { echo "init が少なすぎて停止"; exit 1; }
rm -f $S/tyaw_gh_0.jsonl $S/tyaw_gh_1.jsonl $S/tyaw_gh_2.jsonl
P=(); k=0; for pat in KITCHEN LIVING STUDY; do env PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 RIM=1 BDDL=$S/gtr_bddl INIT=$I YAW=0 $PY $S/tyaw.py $pat 0,1 $S/tyaw_gh_$k.jsonl > $S/tyaw_gh_$k.log 2>&1 < /dev/null & P+=($!); k=$((k+1)); done; for p in $P; do wait $p; done
echo "$(date '+%H:%M') 先生(本当の位置・ホーム始まり): 成功 $(cat $S/tyaw_gh_0.jsonl $S/tyaw_gh_1.jsonl $S/tyaw_gh_2.jsonl | grep -c '"ok": true') / $(cat $S/tyaw_gh_0.jsonl $S/tyaw_gh_1.jsonl $S/tyaw_gh_2.jsonl | wc -l | tr -d ' ') 完走 $(cat $S/tyaw_gh_0.log $S/tyaw_gh_1.log $S/tyaw_gh_2.log | grep -c TYAW_DONE)/3"
for k in 0 1 2; do rm -rf work/t3sub/gh_$k; mkdir -p work/t3sub/gh_$k; done
i=0; for f in $(ls $I | sed 's/\.pruned_init$//'); do cp $S/gtr_bddl/$f.bddl work/t3sub/gh_$((i%3))/; i=$((i+1)); done
rm -f $O/gh_trace_0.jsonl $O/gh_trace_1.jsonl $O/gh_trace_2.jsonl
cd work/t3sub_q; for k in 0 1 2; do p=$((8781+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvh_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8781+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
echo "起動 $n/3"; [ $n = 3 ] || { echo "サーバが起動せず停止"; exit 1; }
P=(); for k in 0 1 2; do env PARC_T3_TRACE=$O/gh_trace_$k.jsonl PARC_T3_TRAJ=$O/gh_traj caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8781+k)) --bddl-dir work/t3sub/gh_$k --init-dir $I --limit 0 --episodes 2 --max-steps 300 --out $O/e2eh_$k.json > $O/e2eh_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
$PY -c "
import json
R=sum((json.load(open(f'$O/e2eh_{k}.json')) for k in range(3)),[])
ok=[r for r in R if r['done'] and not r['collided']]
print('$(date '+%H:%M') ベンチ外(ホーム始まり)提出サーバ: 成功',len(ok),'/',len(R),'ep0',sum(r['ep']==0 for r in ok),'持ち上げ',sum(r['obj_lift_max']>.03 for r in R),'衝突',sum(bool(r['collided']) for r in R),'done',sum(bool(r['done']) for r in R))
bk=lambda r:'book' in r['task']
print('  本を除く: 成功',sum(not bk(r) for r in ok),'/',sum(not bk(r) for r in R))
assert len(R)==2*$i, len(R)"
echo GH_DONE

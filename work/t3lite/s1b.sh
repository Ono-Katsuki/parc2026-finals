#!/bin/zsh
# ★ 11/10 夜 s1.sh の引き継ぎ: 行動の指数平均(AEMA)が規則で 15→20/80・jerk 6.1→3.7 と分かったので、頭の評価と DAgger の収集も指数平均で動かす。
#   付け直し(mini24/rl・rlu・rlp)は s1.sh で済み。学習(MPS)と並べて、規則の指数平均の強さ(0/.3/.5/.7、Qwen は ground811)を測る
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; R=$S/refd/dref5.pt; D=$S/mini24; J=$S/ground811_u40.json
while [ -f $L ]; do sleep 30; done; echo "s1b $$" > $L; trap 'rm -f $L' EXIT
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export NEAR=$S/refd/near5.pt WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4 AEMA
sm() { $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/$1_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') $2: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'))"; }
ev() {   # $1 頭 $2 札 $3 指数平均(0 = なし) $4 = 1 なら規則で動かす
  EP=(); for k in 0 1 2; do env AEMA=${3:-0} ${4:+RULE4=1} caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/$2_$k.json > $D/$2_$k.log 2>&1 & EP+=($!); done; wait $EP || true   # 学習が後ろで走っているので pid を指定して待つ
  [ "$(cat $D/$2_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $2"; exit 1; }
  sm $2 "${4:+規則 }$2 (指数平均 ${3:-0})"; }
teach() {   # $1 = 周、$2 = 頭、$3 = 指数平均
  for k in 0 1 2 3 4 5; do AEMA=$3 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+71)) --eps 8 --shard $k/6 --head $2 --beta .3 > $D/teach_$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 gtr $1"; exit 1; }
  for k in 0 1 2 3 4 5; do AEMA=$3 ENDS_ALL=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks work/t3_u55 --out $D/u$1 --seed $(($1+81)) --eps 8 --shard $k/6 --head $2 --beta .3 > $D/teachu_$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/teachu_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 u55 $1"; exit 1; }
  echo "$(date '+%H:%M') 収集 周 $1: gtr $(grep -h TEACH_DONE $D/teach_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') u55 $(grep -h TEACH_DONE $D/teachu_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}')"; }
tr() { $PY $S/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|周 60|Error|Traceback'; [ -f $2 ] || { echo "頭が出来ず停止 $2"; exit 1; }; }
[ $(free) -ge 6 ] || { echo "空きが 6GB 未満 → 停止"; exit 1; }
DATA=$D/rl,$D/rlu,$D/rlp; H=$D/head_q0.pt
( tr $DATA $H > $D/train_q0.out 2>&1 ) &
TP=$!
for al in 0 .5 .3 .7; do ev $S/mini22/head_s0.pt rule_a$al $al 1; done
wait $TP || { cat $D/train_q0.out; echo "学習が失敗 → 停止"; exit 1; }; cat $D/train_q0.out; [ -f $H ] || { echo "頭が出来ず停止"; exit 1; }
A=$($PY -c "
import json,glob
def sc(a):
    R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/rule_a%s_?.json'%a))),[]); S=[r for r in R if r['success']]; return (len(S), -sorted(r.get('jerk',0) for r in S)[len(S)//2] if S else 0)
print(max(['.5','.3','.7'], key=sc))")
echo "指数平均の強さ: $A を使う"
ev $H q0_a0 0; ev $H q0 $A
for r in 1 2; do
  [ $(free) -ge 4 ] || { echo "空きが 4GB 未満 → 停止"; exit 1; }
  teach $r $H $A; DATA="$DATA,$D/r$r,$D/u$r"; H=$D/head_q$r.pt
  tr $DATA $H; ev $H q$r $A
done
echo S1B_DONE

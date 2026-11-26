#!/bin/zsh
# ★ 11/11 昼 s3a(先生 v5 で付け直した頭 t0)の続き: 補正器を s2c の結果で選び、ホーム始まりの DAgger 2 周 → 頭 t1・t2。
#   物差し: u40 80 本(q2 = 20)と gtrh 132 本(提出サーバ 42〜46)。引数で補正器を指定(遠く 近く)、無ければ s2c の A/B/C から成功(g + u)の最大を選ぶ(同数なら今の A)。
#   s1b との違い: 先生 v5 の旗・ホーム始まり(home_robot 既定)・本当の位置で動かす先生だけ INHAND(TT_INHAND)・1 周の本数を gtr 6 / u55 4 に(前回は 1 周 3 時間)
#   ★ s3c = s3b + yaw 保持(YHOLD)。規則と頭 t0 を保持の有無で比べ、頭の成功(u + g)が 2 本以上落ちなければ保持ありで DAgger を回す(本当の位置 82 本で 62 → 69、robosuite は回転の指令が厳密に 0 のとき向きの目標を置き直さない)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini25; E=$S/perc6ev
until grep -qE "S3A_DONE|停止" $S/s3a.out 2>/dev/null; do sleep 30; done
grep -q S3A_DONE $S/s3a.out || { echo "s3a が止まっている → 停止"; exit 1; }
if [ -n "$2" ]; then R=$1; N=$2; else
  until grep -qE "S2C_DONE|停止" $S/s2c.out 2>/dev/null; do sleep 30; done
  grep -q S2C_DONE $S/s2c.out || { echo "s2c が止まっている → 停止"; exit 1; }
  P=$($PY -c "
import json,glob
n=lambda t: sum(r['success'] for f in glob.glob('$E/%s_?.json'%t) for r in json.load(open(f)))
sc={k: n(k+'_g')+n(k+'_u') for k in 'ABC'}; bv=n('BV_g')+n('BV_u')
print(max('ABC', key=lambda k: (sc[k], -'ABC'.index(k))), sc['A'], sc['B'], sc['C'], bv)")
  echo "s2c の成功(g + u): A B C BV = ${P#* } → 補正器 ${P%% *}"
  set -- ${=P}; [ $(($5 - $3)) -gt -5 ] || { echo "v5 の旗が見える量の規則で 5 本以上悪い → 停止"; exit 1; }
  case $1 in A) R=$S/refd/dref5.pt; N=$S/refd/near5.pt;; B) R=$S/refd/dref6.pt; N=$S/refd/near6.pt;; C) R=$S/refd/dref6.pt; N=$S/refd/near6b.pt;; esac
fi
[ -f $R ] && [ -f $N ] || { echo "補正器が無い → 停止"; exit 1; }
echo "補正器: $R $N" ; echo "$R $N" > $D/refiners.txt
while [ -f $L ]; do sleep 30; done; echo "s3c $$" > $L; trap 'rm -f $L' EXIT
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4
ev() {   # $1 頭 $2 札: u40 と gtrh を並べて(6 本)
  EP=()
  for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/$2_u_$k.json > $D/$2_u_$k.log 2>&1 < /dev/null & EP+=($!); done
  for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/$2_g_$k.json > $D/$2_g_$k.log 2>&1 < /dev/null & EP+=($!); done
  for p in $EP; do wait $p || true; done
  for w in u g; do
    [ "$(cat $D/$2_${w}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $2 $w"; exit 1; }
    $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/$2_${w}_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') 頭 $2 $w: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'))"
  done; }
teach() {   # $1 = 周、$2 = 頭
  TP=(); for k in 0 1 2 3 4 5; do TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+91)) --eps 6 --shard $k/6 --head $2 --beta .3 > $D/teach_$1_$k.log 2>&1 < /dev/null & TP+=($!); done; for p in $TP; do wait $p || true; done
  [ "$(cat $D/teach_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 gtr $1"; exit 1; }
  TP=(); for k in 0 1 2 3 4 5; do TT_INHAND=1 ENDS_ALL=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks work/t3_u55 --out $D/u$1 --seed $(($1+101)) --eps 4 --shard $k/6 --head $2 --beta .3 > $D/teachu_$1_$k.log 2>&1 < /dev/null & TP+=($!); done; for p in $TP; do wait $p || true; done
  [ "$(cat $D/teachu_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 u55 $1"; exit 1; }
  echo "$(date '+%H:%M') 収集 周 $1: gtr $(grep -h TEACH_DONE $D/teach_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') u55 $(grep -h TEACH_DONE $D/teachu_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}')"; }
tr() { $PY $S/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|周 60|Error|Traceback'; [ -f $2 ] || { echo "頭が出来ず停止 $2"; exit 1; }; }
[ $(free) -ge 5 ] || { echo "空きが 5GB 未満 → 停止"; exit 1; }
DATA=$D/rl,$D/rlu,$D/rlp,$D/rl2,$D/rlu2; H=$D/head_t0.pt
n() { $PY -c "
import json,glob; print(sum(r['success'] for w in 'ug' for f in glob.glob('$D/$1_%s_?.json' % w) for r in json.load(open(f))))"; }
RULE4=1 ev $H rv; RULE4=1 YHOLD=1 ev $H rvh
ev $H t0; YHOLD=1 ev $H t0h
A0=$(n t0); A1=$(n t0h); echo "規則(u + g): 保持なし $(n rv) あり $(n rvh) | 頭 t0: 保持なし $A0 あり $A1"
if [ $((A1 - A0)) -ge -1 ]; then export YHOLD=1; else export YHOLD=0; fi; echo "YHOLD=$YHOLD で DAgger"
for r in 1 2; do
  [ $(free) -ge 4 ] || { echo "空きが 4GB 未満 → 停止"; exit 1; }
  teach $r $H; DATA="$DATA,$D/r$r,$D/u$r"; H=$D/head_t$r.pt
  tr $DATA $H; ev $H t$r
done
echo S3C_DONE

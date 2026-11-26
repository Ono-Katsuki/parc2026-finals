#!/bin/zsh
# ★ 11/11 昼 s3d = s3c の差し替え。頭 t0(先生 v5 で付け直し)から、補正器を s2c の結果で選び、新しい旗を確かめてからホーム始まりの DAgger 2 周 → 頭 t1・t2。
#   新しい旗 X = YHOLD=1(yaw 保持: 本当の位置 82 本で 62 → 69)+ WIDEW=.0396(幅広掴みの上限: 公式スープ 2 → 19/20、82 本は 1 本ずつ一致)+ GOFS=1(本は中心の 10cm 上の縁: 公式の本 0 → 20/20)
#   物差し: u40 80 本(q2 = 20)・gtrh 132 本(提出サーバ 42〜46)・o = 公式の配布 3 課題 × 公式 init 0〜9(学習に入れていない課題・公式の作りの init。Qwen の答えは ground_off4.json)
#   採否: 頭 t0 の成功(u + g + o)が旗 X で 2 本以上落ちなければ X で DAgger。落ちたら yaw 保持だけを測り、同じ基準で決める。
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini25; E=$S/perc6ev; F=$HOME/dev/PARC2026_final/compe/t3/assets
grep -q S3A_DONE $S/s3a.out || { echo "s3a が終わっていない → 停止"; exit 1; }
[ "$($PY -c "import json; print(len(json.load(open('$S/ground_off4.json'))))")" = 80 ] || { echo "公式課題の Qwen の答えが 80 本無い → 停止"; exit 1; }
until grep -qE "S2C_DONE|停止" $S/s2c.out 2>/dev/null; do sleep 30; done
grep -q S2C_DONE $S/s2c.out || { echo "s2c が止まっている → 停止"; exit 1; }
P=$($PY -c "
import json,glob
n=lambda t: sum(r['success'] for f in glob.glob('$E/%s_?.json'%t) for r in json.load(open(f)))
sc={k: n(k+'_g')+n(k+'_u') for k in 'ABC'}; bv=n('BV_g')+n('BV_u')
print(max('ABC', key=lambda k: (sc[k], -'ABC'.index(k))), sc['A'], sc['B'], sc['C'], bv)")
echo "s2c の成功(g + u): A B C BV = ${P#* } → 補正器 ${P%% *}"
set -- ${=P}; if [ $(($5 - $3)) -le -5 ]; then echo "v5 の旗が見える量の規則で 5 本以上悪い → 停止"; exit 1; fi
case $1 in A) R=$S/refd/dref5.pt; N=$S/refd/near5.pt;; B) R=$S/refd/dref6.pt; N=$S/refd/near6.pt;; C) R=$S/refd/dref6.pt; N=$S/refd/near6b.pt;; esac
if [ ! -f $R ] || [ ! -f $N ]; then echo "補正器が無い → 停止"; exit 1; fi
echo "補正器: $R $N" ; echo "$R $N" > $D/refiners.txt
while [ -f $L ]; do sleep 30; done; echo "s3d $$" > $L; trap 'rm -f $L' EXIT
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4 YHOLD WIDEW GOFS
ev() {   # $1 頭 $2 札 $3 物差し(既定 "u g o"): u40 と gtrh を並べて(6 本)→ 公式の配布 3 課題(3 本)
  W=${3:-u g o}
  if [[ $W == *u* ]]; then EP=()
    for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/$2_u_$k.json > $D/$2_u_$k.log 2>&1 < /dev/null & EP+=($!); done
    for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/$2_g_$k.json > $D/$2_g_$k.log 2>&1 < /dev/null & EP+=($!); done
    for p in $EP; do wait $p || true; done
  fi
  if [[ $W == *o* ]]; then EP=()
    for k in 0 1 2; do EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $S/ground_off4.json --shard $k/3 --out $D/$2_o_$k.json > $D/$2_o_$k.log 2>&1 < /dev/null & EP+=($!); done
    for p in $EP; do wait $p || true; done
  fi
  for w in ${=W}; do
    if [ "$(cat $D/$2_${w}_?.log | grep -c EVAL_DONE)" != 3 ]; then echo "評価が完走せず停止 $2 $w"; exit 1; fi
    $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/$2_${w}_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') $2 $w: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'), '| 課題別', ' '.join('%s %d/%d' % (t[9:20], sum(r['success'] for r in R if r['task']==t), sum(r['task']==t for r in R)) for t in sorted({r['task'] for r in R})) if '$w'=='o' else '')"
  done; }
n() { $PY -c "
import json,glob; print(sum(r['success'] for w in '${2:-ugo}' for f in glob.glob('$D/$1_%s_?.json' % w) for r in json.load(open(f))))"; }
teach() {   # $1 = 周、$2 = 頭
  TP=(); for k in 0 1 2 3 4 5; do TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+91)) --eps 6 --shard $k/6 --head $2 --beta .3 > $D/teach_$1_$k.log 2>&1 < /dev/null & TP+=($!); done; for p in $TP; do wait $p || true; done
  if [ "$(cat $D/teach_$1_?.log | grep -c TEACH_DONE)" != 6 ]; then echo "収集が完走せず停止 gtr $1"; exit 1; fi
  TP=(); for k in 0 1 2 3 4 5; do TT_INHAND=1 ENDS_ALL=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks work/t3_u55 --out $D/u$1 --seed $(($1+101)) --eps 4 --shard $k/6 --head $2 --beta .3 > $D/teachu_$1_$k.log 2>&1 < /dev/null & TP+=($!); done; for p in $TP; do wait $p || true; done
  if [ "$(cat $D/teachu_$1_?.log | grep -c TEACH_DONE)" != 6 ]; then echo "収集が完走せず停止 u55 $1"; exit 1; fi
  echo "$(date '+%H:%M') 収集 周 $1: gtr $(grep -h TEACH_DONE $D/teach_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') u55 $(grep -h TEACH_DONE $D/teachu_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}')"; }
tr() { $PY $S/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|周 60|Error|Traceback'; if [ ! -f $2 ]; then echo "頭が出来ず停止 $2"; exit 1; fi; }
if [ $(free) -lt 5 ]; then echo "空きが 5GB 未満 → 停止"; exit 1; fi
DATA=$D/rl,$D/rlu,$D/rlp,$D/rl2,$D/rlu2; H=$D/head_t0.pt
X=(YHOLD=1 WIDEW=.0396 GOFS=1)
ev $H t0
env $X true; export $X; ev $H t0x; RULE4=1 ev $H rvx; unset YHOLD WIDEW GOFS
RULE4=1 ev $H rv o
A0=$(n t0); A1=$(n t0x); echo "頭 t0(u + g + o): 旗なし $A0 旗 X $A1 | 規則: 旗 X $(n rvx)(o だけ: 旗なし $(n rv o) 旗 X $(n rvx o))"
if [ $((A1 - A0)) -ge -1 ]; then export $X; echo "旗 X を採る"
else
  YHOLD=1 ev $H t0h; A2=$(n t0h); echo "頭 t0 yaw 保持だけ: $A2"
  if [ $((A2 - A0)) -ge -1 ]; then export YHOLD=1; echo "yaw 保持だけ採る"; else echo "旗は採らない"; fi
fi
for r in 1 2; do
  if [ $(free) -lt 4 ]; then echo "空きが 4GB 未満 → 停止"; exit 1; fi
  teach $r $H; DATA="$DATA,$D/r$r,$D/u$r"; H=$D/head_t$r.pt
  tr $DATA $H; ev $H t$r
done
echo S3D_DONE

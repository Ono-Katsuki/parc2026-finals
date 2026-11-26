#!/bin/zsh
# ★ 11/11 perc6(ホーム始まり・縁つまみで集め直した補正器 dref6 / near6 / near6b)を規則(RULE4・AEMA .3)で旧と比べる。
#   物差し: gtrh(ベンチ外 66 課題 × 学習していない init 2、ホーム始まり)と u40。Qwen の答えは提出サーバと同じ 2 本(gtrh は qwen_gtr.py で作る)。
#   条件: A = dref5+near5(今の提出) / B = dref6+near6 / C = dref6+near6b / BV = B + 先生 v5 の旗(s2a の BM を差し替え)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/perc6ev; mkdir -p $D; H=$S/mini24/head_q2.pt
until grep -qE "PERC6_TRAIN_DONE|停止" $S/perc6_train.out 2>/dev/null; do sleep 30; done
grep -q PERC6_TRAIN_DONE $S/perc6_train.out || { echo "perc6 の学習が止まっている → 停止"; exit 1; }
while [ -f $L ]; do sleep 30; done; echo "s2c $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
[ -f $S/ground_gtrh.json ] || { caffeinate -i $PY $S/qwen_gtr.py $S/ground_gtrh.json > $D/qwen_gtr.log 2>&1 < /dev/null; grep -q QWEN_GTR_DONE $D/qwen_gtr.log || { echo "Qwen の答えが完走せず停止"; exit 1; }; }
$PY -c "
import json, statistics as st; R = json.load(open('$S/ground_gtrh.json')); print('$(date +%H:%M) Qwen gtrh:', len(R), '本 掴む点の水平 中央', round(100 * st.median(r['pick_xy'] for r in R), 1), 'cm 置き場', round(100 * st.median(r['place_xy'] for r in R if r['place_xy'] is not None), 1), 'cm')"
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 RULE4=1 AEMA=.3
EV=()
ev() {   # $1 = 札  $2 = 遠くの補正器  $3 = 近くの補正器  $4 = 物差し(g/u)  残り = 旗。裏で 3 本走らせ pid を EV に積む
  tag=$1_$4; R=$2; N=$3; W=$4; shift 4
  if [ $W = g ]; then A=(--list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json); else A=(--qwen-json $S/ground811_u40.json); fi
  for k in 0 1 2; do env NEAR=$N $@ caffeinate -i $PY $S/mini4.py eval --ref $R --head $H $A --shard $k/3 --out $D/${tag}_$k.json > $D/${tag}_$k.log 2>&1 < /dev/null & EV+=($!); done
}
fin() { for p in $EV; do wait $p || true; done; EV=()
  for tag in $@; do
    [ "$(cat $D/${tag}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $tag"; exit 1; }
    $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/${tag}_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') 規則 $tag: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'5cm以内',sum(r['ee_min']<.05 for r in R),'衝突',sum(r['collided'] for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'))"
  done; }
R5=$S/refd/dref5.pt; R6=$S/refd/dref6.pt; N5=$S/refd/near5.pt; N6=$S/refd/near6.pt; N6B=$S/refd/near6b.pt
ev A $R5 $N5 g X=0; ev B $R6 $N6 g X=0; fin A_g B_g
ev C $R6 $N6B g X=0; ev B $R6 $N6 u X=0; fin C_g B_u
ev C $R6 $N6B u X=0; ev A $R5 $N5 u X=0; fin C_u A_u
V5=(MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1)   # ★ 11/11 12:30 先生 v5(本当の位置 82 本で 58 → 69、失い 0)を見える量の規則で確かめる
ev BV $R6 $N6 g $V5; ev BV $R6 $N6 u $V5; fin BV_g BV_u
echo S2C_DONE

#!/bin/zsh
# ★ 11/10 夜 頭を「最良の設定に揃えた規則」(q2 = 15/80・ep0 8・持ち上げ 28、mini3 の最良規則 16〜19 と同水準)で学習し直す。
#   規則: 縁は名前の定数 + 指の向きの壁(RVIS2・RIMV_AX、マグも)・WIDE・MISSW .002 / 見え方: near5・置き場所は Qwen ±5mm(PLACE_CLIP)
#   手順: 既存の手本を付け直し → 頭 q0 → u40 → DAgger 2 周(gtr 78 課題 × 8 + u55 55 課題 × 8、新しい見え方での状態を足す)→ 頭 q1・q2 → u40
#   物差し: u40 80 本、Qwen は ground811(掴む ft7・置く ft11、規則 19/80)。合格線は頭 8/80 以上(前 4/80)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; R=$S/refd/dref5.pt; D=$S/mini24; mkdir -p $D; J=$S/ground811_u40.json
until grep -qE "R4P_DONE|停止" $S/r4p.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "s1 $$" > $L; trap 'rm -f $L' EXIT
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export NEAR=$S/refd/near5.pt WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4 AEMA
ev() { for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $2"; exit 1; }
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_$2_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') 頭 $2: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'規則だけ閉じる30step以上',sum(r['gmax']>=30 for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'))"; }
teach() {   # $1 = 周、$2 = 頭(空なら先生だけ)
  HA=(); [ -n "$2" ] && HA=(--head $2 --beta .3)
  for k in 0 1 2 3 4 5; do DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+71)) --eps 8 --shard $k/6 $HA > $D/teach_$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 gtr $1"; exit 1; }
  for k in 0 1 2 3 4 5; do ENDS_ALL=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks work/t3_u55 --out $D/u$1 --seed $(($1+81)) --eps 8 --shard $k/6 $HA > $D/teachu_$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/teachu_$1_?.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止 u55 $1"; exit 1; }
  grep -h TEACH_DONE $D/teach_$1_?.log $D/teachu_$1_?.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 周 '$1' 成功",s"/"n,"コマ",f}'; }
tr() { $PY $S/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|周 60|Error|Traceback'; [ -f $2 ] || { echo "頭が出来ず停止 $2"; exit 1; }; }
[ $(free) -ge 6 ] || { echo "空きが 6GB 未満 → 停止"; exit 1; }
SRC=$S/mini7/r0,$S/mini7/r1,$S/mini7/r2,$S/mini7/r3,$S/mini7/r4,$S/mini7/r5,$S/mini11/r6,$S/mini11/r7,$S/mini12/r8,$S/mini12/r9,$S/mini13/r10,$S/mini13/r11,$S/mini14/r0,$S/mini14/r1
$PY $S/relabel.py --data $SRC --out $D/rl 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini16/u0 --out $D/rlu --bddl work/t3_u55 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini17/ph,$S/mini17/ph2 --out $D/rlp 2>&1 | tail -1
echo "$(date '+%H:%M') 付け直し gtr $(ls $D/rl | wc -l) u55 $(ls $D/rlu | wc -l) プール $(ls $D/rlp | wc -l) (空き $(free)GB)"
DATA=$D/rl,$D/rlu,$D/rlp; H=$D/head_q0.pt
tr $DATA $H; ev $H q0
for r in 1 2; do
  [ $(free) -ge 4 ] || { echo "空きが 4GB 未満 → 停止"; exit 1; }
  teach $r $H; DATA="$DATA,$D/r$r,$D/u$r"; H=$D/head_q$r.pt
  tr $DATA $H; ev $H q$r
done
echo S1_DONE

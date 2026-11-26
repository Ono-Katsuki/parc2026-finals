#!/bin/zsh
# ★ 11/09 BOW を 0 にした頭は持ち上げ 20(head_5 は 10)だが運んで置けない(先生の成功 9% で運ぶ場面が少ない)→ 本当の位置の先生で動かす割合 DRIVE_TRUE .2→.6 で運ぶ場面を増やす。BOW_ZERO・DREF_CLIP .04
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; S=work/t3lite/mini7; D=work/t3lite/mini12; mkdir -p $D; J=work/t3lite/ground8_u40.json
until grep -qE "BOWZ_DONE|停止" work/t3lite/bowz.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "dagbz $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 DREF_CLIP=.04 BOW_ZERO=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭 $2:"; sum $D/u40_$2_*.log; grep -h "成功 True" $D/u40_$2_*.log | cut -c1-90 || true; }
DATA="$S/r0,$S/r1,$S/r2,$S/r3,$S/r4,$S/r5,work/t3lite/mini11/r6,work/t3lite/mini11/r7"; H=work/t3lite/mini11/head_bz7.pt
for r in 8 9; do
  export DRIVE_TRUE=.6; AR=(--eps 8 --head $H --beta .3)
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$r --seed $((r+31)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_${r}_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  grep -h TEACH_DONE $D/teach_${r}_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 周 '$r' 成功",s"/"n,"コマ",f}'; unset DRIVE_TRUE
  DATA="$DATA,$D/r$r"; H=$D/head_$r.pt; $PY work/t3lite/mini3.py train --data $DATA --head $H 2>&1 | grep -E '試行|周 60|Error|Traceback'
  ev $H $r
done
echo DAGBZ_DONE

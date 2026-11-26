#!/bin/zsh
# ★ 11/08 縁は手先側の壁(頭から見える)+ 指示文の単語 32 箱を頭へ。sd の下限
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini7; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day7 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
DATA=""
for r in 0 1; do
  if [ $r = 0 ]; then export DRIVE_TRUE=.5; AR=(--eps 8); else export DRIVE_TRUE=.2; AR=(--eps 8 --head $D/head_0.pt --beta .3); fi
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$r --seed $((r+31)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_${r}_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  grep -h TEACH_DONE $D/teach_${r}_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 成功",s"/"n,"コマ",f}'; unset DRIVE_TRUE
  DATA="$DATA${DATA:+,}$D/r$r"; $PY work/t3lite/mini3.py train --data $DATA --head $D/head_$r.pt 2>&1 | grep -E '試行|周 |Error|Traceback'
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_$r.pt --qwen-json $J --shard $k/3 --out $D/u40_${r}_$k.json > $D/u40_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_${r}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭だけ 周 $r:"; sum $D/u40_${r}_*.log; grep -h "成功 True" $D/u40_${r}_*.log | cut -c1-100 || true
done
echo DAY7_DONE

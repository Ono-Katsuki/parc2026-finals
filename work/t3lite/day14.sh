#!/bin/zsh
# ★ 11/08 先生が生徒のためらいを追認していた(開いている途中なら開け)→ TFIX=1。(1) 規則の測定で 6/80 を割らないか (2) TFIX の手本だけで DAgger 周 a・b(mini9)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini9; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day14 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 NEAR=work/t3lite/refd/near1.pt TFIX=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/rule_$k.json > $D/rule_$k.log 2>&1 & done; wait
[ "$(cat $D/rule_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
echo "規則 TFIX:"; sum $D/rule_*.log
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭 $2:"; sum $D/u40_$2_*.log; grep -h "成功 True" $D/u40_$2_*.log | cut -c1-90 || true; }
DATA=""; H=work/t3lite/mini7/head_5.pt; s=0
for r in a b; do
  s=$((s+1)); export DRIVE_TRUE=.2; AR=(--eps 8 --head $H --beta .3)
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$r --seed $((s+51)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_${r}_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  grep -h TEACH_DONE $D/teach_${r}_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 周 '$r' 成功",s"/"n,"コマ",f}'; unset DRIVE_TRUE
  DATA="$DATA${DATA:+,}$D/r$r"; H=$D/head_$r.pt; $PY work/t3lite/mini3.py train --data $DATA --head $H 2>&1 | grep -E '試行|切り替え|周 60|Error|Traceback'; [ -f $H ] || { echo 学習失敗; exit 1; }
  ev $H $r
done
echo DAY14_DONE

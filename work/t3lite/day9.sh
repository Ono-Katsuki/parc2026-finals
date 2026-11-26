#!/bin/zsh
# ★ 11/08 夜間: 縁つまみ入りの規則に補正器の出力を渡した上限(測定専用)→ mini7 に DAgger の周 4・5
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini7; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day9 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/rule_$k.json > $D/rule_$k.log 2>&1 & done; wait
[ "$(cat $D/rule_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
echo "規則(縁つまみ)+ 補正器 + Qwen:"; sum $D/rule_*.log; grep -h "成功 True" $D/rule_*.log | cut -c1-100 || true; echo RULE_DONE
DATA="$D/r0,$D/r1,$D/r2,$D/r3"
for r in 4 5; do
  export DRIVE_TRUE=.2; AR=(--eps 8 --head $D/head_$((r-1)).pt --beta .3)
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$r --seed $((r+31)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_${r}_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  grep -h TEACH_DONE $D/teach_${r}_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 成功",s"/"n,"コマ",f}'; unset DRIVE_TRUE
  DATA="$DATA${DATA:+,}$D/r$r"; $PY work/t3lite/mini3.py train --data $DATA --head $D/head_$r.pt 2>&1 | grep -E '試行|周 |Error|Traceback'
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_$r.pt --qwen-json $J --shard $k/3 --out $D/u40_${r}_$k.json > $D/u40_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_${r}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭だけ 周 $r:"; sum $D/u40_${r}_*.log; grep -h "成功 True" $D/u40_${r}_*.log | cut -c1-100 || true
done
echo DAY9_DONE

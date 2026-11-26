#!/bin/zsh
# ★ 11/09 指示文の箱(BOW)を 0 にした頭。学習外で頭が寄らない(Qwen 5cm 内 53 のうち 10)のが課題の覚え込みかを確かめる。見え方は提出の形(DREF_CLIP=.04・near なし)。head_5 は同条件 5/80
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; S=work/t3lite/mini7; D=work/t3lite/mini11; J=work/t3lite/ground8_u40.json
until grep -qE "DAG11_DONE|停止" work/t3lite/dag11.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "bowz $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 DREF_CLIP=.04 BOW_ZERO=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭 $2:"; sum $D/u40_$2_*.log; grep -h "成功 True" $D/u40_$2_*.log | cut -c1-80 || true; }
B="$S/r0,$S/r1,$S/r2,$S/r3,$S/r4,$S/r5"
$PY work/t3lite/mini3.py train --data $B --head $D/head_bz5.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'; ev $D/head_bz5.pt bz5
$PY work/t3lite/mini3.py train --data $B,$D/r6,$D/r7 --head $D/head_bz7.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'; ev $D/head_bz7.pt bz7
echo BOWZ_DONE

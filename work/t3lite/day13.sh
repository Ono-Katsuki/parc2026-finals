#!/bin/zsh
# ★ 11/08 頭の真似(閉じる瞬間)を直す 3 案: A = near1 のデータだけ / B = 全部 + GW5 / C = near1 だけ + GW5。学習 → u40
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; S=work/t3lite/mini7; D=work/t3lite/mini8; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day13 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 NEAR=work/t3lite/refd/near1.pt
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭 $2:"; sum $D/u40_$2_*.log; grep -h "成功 True" $D/u40_$2_*.log | cut -c1-90 || true; }
ALL="$S/r0,$S/r1,$S/r2,$S/r3,$S/r4,$S/r5,$D/r6,$D/r7"; NR="$D/r6,$D/r7"
tr() { GW=$3 $PY work/t3lite/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|切り替え|周 60|TRAIN_DONE|Error|Traceback'; [ -f $2 ] || { echo "学習失敗"; exit 1; }; }
tr $NR $D/head_A.pt 1; tr $ALL $D/head_B.pt 5; tr $NR $D/head_C.pt 5
ev $D/head_A.pt A; ev $D/head_B.pt B; ev $D/head_C.pt C
echo DAY13_DONE

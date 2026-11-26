#!/bin/zsh
# ★ 11/08 両側本当の位置で 12/80(推定 6)。本当の位置に水平ずれ σ を足して成功の曲線: 今の推定の誤差(掴む 1.1cm・置く 4.7cm)でどこまで落ちるか、どの精度で 12 に届くか
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day19 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 TRUE_PICK=1 TRUE_PLACE=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for sg in .005 .01 .02 .04; do
  for k in 0 1 2; do TRUE_NOISE=$sg caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/tn${sg}_$k.json > $D/tn${sg}_$k.log 2>&1 & done; wait
  [ "$(cat $D/tn${sg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $sg"; exit 1; }
  echo "両側本当 + ずれ σ=$sg:"; sum $D/tn${sg}_*.log
done
echo DAY19_DONE

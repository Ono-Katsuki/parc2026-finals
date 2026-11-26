#!/bin/zsh
# ★ 11/08 片側だけずらす: 掴む側と置く側のどちらの誤差が効くか(day19 は両側 1cm まで 14/80 で落ちない)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day20 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 TRUE_PICK=1 TRUE_PLACE=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for cfg in pick:.02 pick:.04 place:.02 place:.04; do side=${cfg%%:*}; sg=${cfg##*:}; if [ $side = pick ]; then export TN_PICK=1 TN_PLACE=0; else export TN_PICK=0 TN_PLACE=1; fi
  for k in 0 1 2; do TRUE_NOISE=$sg caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/tn${side}${sg}_$k.json > $D/tn${side}${sg}_$k.log 2>&1 & done; wait
  [ "$(cat $D/tn${side}${sg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $sg"; exit 1; }
  echo "両側本当 + ${side} だけずれ σ=$sg:"; sum $D/tn${side}${sg}_*.log
done
echo DAY19_DONE

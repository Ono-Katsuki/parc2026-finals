#!/bin/zsh
# ★ 11/09 Qwen 1400 step(ground9)の答えで規則を near1 の推定の経路で測る。ground8 は day11 で 6/80
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; J=work/t3lite/ground9_u40.json
while [ -f $L ]; do sleep 30; done; echo "g9rule $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 NEAR=work/t3lite/refd/near1.pt
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for sg in g9; do
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/g9rule${sg}_$k.json > $D/g9rule${sg}_$k.log 2>&1 & done; wait
  [ "$(cat $D/g9rule${sg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $sg"; exit 1; }
  echo "置く誤差 $sg:"; grep -ho "置く誤差 [0-9.-]* 遠 [0-9.-]*" $D/g9rule${sg}_*.log | $PY -c "import sys,numpy as n; r=[l.split() for l in sys.stdin]; a=[float(x[1]) for x in r if float(x[1])>=0]; b=[float(x[3]) for x in r if float(x[3])>=0]; print('置く誤差 中央', round(n.median(a)*100,2), 'cm 遠', round(n.median(b)*100,2), 'cm n', len(a))"; sum $D/g9rule${sg}_*.log
done
echo G9RULE_DONE

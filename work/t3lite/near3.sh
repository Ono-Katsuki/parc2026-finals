#!/bin/zsh
# ★ 11/09 near1 は見当 σ1cm で学習 → dref4 を絞ると 0/80。見当 σ3cm・高さ σ2cm で学び直し(near3)、段重ねのまま / dref4 なし(Qwen の見当に直接)を測る
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; J=work/t3lite/ground8_u40.json
until grep -qE "DCLIP_DONE|停止" work/t3lite/dclip.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "near3 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 NEAR=work/t3lite/refd/near1.pt
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
RD=work/t3lite/refd; caffeinate -i $PY work/t3lite/near_ref.py train --feats $RD/near1.npz --out $RD/near3.pt --nh .03 --nz .02 > $RD/near3_train.log 2>&1
grep -q NEAR_REF_DONE $RD/near3_train.log || { echo "学習が完走せず停止"; exit 1; }; grep -E "課題外|別init" $RD/near3_train.log | tail -2
export NEAR=$RD/near3.pt
for sg in stack qonly; do export SENSE_CLIP=.1; unset SENSE_ZCLIP; case $sg in stack) unset DREF_CLIP;; qonly) export DREF_CLIP=.0001;; esac
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/near3${sg}_$k.json > $D/near3${sg}_$k.log 2>&1 & done; wait
  [ "$(cat $D/near3${sg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $sg"; exit 1; }
  echo "置く誤差 $sg:"; grep -ho "置く誤差 [0-9.-]* 遠 [0-9.-]*" $D/near3${sg}_*.log | $PY -c "import sys,numpy as n; r=[l.split() for l in sys.stdin]; a=[float(x[1]) for x in r if float(x[1])>=0]; b=[float(x[3]) for x in r if float(x[3])>=0]; print('置く誤差 中央', round(n.median(a)*100,2), 'cm 遠', round(n.median(b)*100,2), 'cm n', len(a))"; sum $D/near3${sg}_*.log
done
echo NEAR3_DONE

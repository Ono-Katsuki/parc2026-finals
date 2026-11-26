#!/bin/zsh
# ★ 11/09 提出物の頭(mini7 head_5)に dref4 を Qwen の見当から 4cm に留める後処理を足す(規則では持ち上げ 17→23)。提出版(near なし)は env -i で 3/80、near1 付きで 3/80
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; S=work/t3lite/mini7; D=work/t3lite/mini10; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "headclip $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 DREF_CLIP=.04
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for sg in nonear near1; do unset NEAR; if [ $sg = near1 ]; then export NEAR=work/t3lite/refd/near1.pt; fi
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $S/head_5.pt --qwen-json $J --shard $k/3 --out $D/hc${sg}_$k.json > $D/hc${sg}_$k.log 2>&1 & done; wait
  [ "$(cat $D/hc${sg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止 $sg"; exit 1; }
  echo "頭 h5 + dref4 4cm ($sg):"; sum $D/hc${sg}_*.log; grep -h "成功 True" $D/hc${sg}_*.log | cut -c1-80 || true
done
echo HEADCLIP_DONE

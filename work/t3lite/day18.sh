#!/bin/zsh
# ★ 11/08 推定の経路(--sense-teacher)に両側とも本当の位置: 17 に近ければ律速は位置の精度、6 前後なら経路そのもの(持ち上げ判定・高さの固定など)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day18 $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 TRUE_PICK=1 TRUE_PLACE=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/both_$k.json > $D/both_$k.log 2>&1 & done; wait
[ "$(cat $D/both_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
echo "推定の経路 + 両側本当:"; sum $D/both_*.log; grep -h "成功 True" $D/both_*.log | cut -c1-80 || true
echo DAY18_DONE

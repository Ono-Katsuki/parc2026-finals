#!/bin/zsh
# ★ 11/08 置き場所側の近距離補正器 nearp1(持っている間・置き場所 30cm 以内、見当の雑音 水平 4cm・高さ 1.5cm)→ 規則の測定(near1 + nearp1)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; RD=work/t3lite/refd; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day16 $$" > $L; trap 'rm -f $L' EXIT
caffeinate -i $PY work/t3lite/near_ref.py feats --mode place --near .3 --data $RD/s1,$RD/s2,$RD/s3,$RD/b1,$RD/m1 --out $RD/nearp1.npz --frames 30000 > $RD/nearp1_feats.log 2>&1
grep -q NEAR_FEATS_DONE $RD/nearp1_feats.log || { echo FEATS_FAIL; exit 1; }
caffeinate -i $PY work/t3lite/near_ref.py train --mode place --nh .04 --nz .015 --feats $RD/nearp1.npz --out $RD/nearp1.pt > $RD/nearp1_train.log 2>&1
grep -q NEAR_REF_DONE $RD/nearp1_train.log || { echo TRAIN_FAIL; exit 1; }
grep -A2 "^周 25" $RD/nearp1_train.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 NEAR=$RD/near1.pt NEAR_PLACE=$RD/nearp1.pt TFIX=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/np_$k.json > $D/np_$k.log 2>&1 & done; wait
[ "$(cat $D/np_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
echo "規則 near1 + nearp1:"; sum $D/np_*.log; grep -h "成功 True" $D/np_*.log | cut -c1-80 || true
echo DAY16_DONE

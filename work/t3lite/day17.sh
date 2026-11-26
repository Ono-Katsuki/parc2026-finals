#!/bin/zsh
# ★ 11/08 全プール(43k 本・ローカル)で近距離補正器を作り直す(ユーザーの指示)→ 規則で day16(先生 1,895 本)と比べる
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini10; RD=work/t3lite/refd; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "day17 $$" > $L; trap 'rm -f $L' EXIT
for m in pick place; do
  caffeinate -i $PY work/t3lite/pool_near.py --mode $m --out $RD/pool_$m.npz --frames 25000 --per 4 > $RD/pool_${m}_feats.log 2>&1
  grep -q POOL_NEAR_DONE $RD/pool_${m}_feats.log || { echo "FEATS_FAIL $m"; exit 1; }; tail -1 $RD/pool_${m}_feats.log
  if [ $m = pick ]; then NA=(--nh .01 --nz .005); else NA=(--nh .04 --nz .015); fi
  caffeinate -i $PY work/t3lite/near_ref.py train --mode $m $NA --feats $RD/pool_$m.npz --out $RD/pool_$m.pt > $RD/pool_${m}_train.log 2>&1
  grep -q NEAR_REF_DONE $RD/pool_${m}_train.log || { echo "TRAIN_FAIL $m"; exit 1; }; grep -A2 "^周 25" $RD/pool_${m}_train.log
done
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $D/$1_$k.json > $D/$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/$1_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }; echo "規則 $1:"; sum $D/$1_*.log; grep -h "成功 True" $D/$1_*.log | cut -c1-80 || true; }
NEAR=$RD/pool_pick.pt NEAR_PLACE=$RD/pool_place.pt ev poolboth
NEAR=$RD/near1.pt NEAR_PLACE=$RD/pool_place.pt ev near1_poolplace
echo DAY17_DONE

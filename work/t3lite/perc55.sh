#!/bin/zsh
# ★ 11/10 網羅を補正器にも: u55 の課題(初期状態は順方向の終わり + ずらし、評価の init 0/1 とは別)で補正器の手本を集め、dref5・near5 を学び直す → 規則(推定の経路)で dref4+near1(6/80)と比べる
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/refd; M=work/t3lite/mini18; mkdir -p $M; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "perc55 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 ENDS_ALL=1
for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/refine_collect.py --tasks work/t3_u55 --out $D/u1 --eps 6 --seed 7 --shard $k/6 > $D/cu_$k.log 2>&1 & done; wait
[ "$(cat $D/cu_*.log | grep -c COLLECT_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
echo "u55 の補正器の手本 $(ls $D/u1 | wc -l)"
caffeinate -i $PY work/t3lite/dino_feats.py --data $D/s1,$D/s2,$D/s3,$D/b1,$D/m1,$D/u1 --out $D/dino3.npz --frames 110000 > $D/dino3.log 2>&1; tail -1 $D/dino3.log | cut -c1-100
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino3.npz --out $D/dref5.pt --epochs 14 --drop .15 --abs > $D/dtrain5.log 2>&1; grep -E "課題外|別init" $D/dtrain5.log | tail -2 | cut -c1-200
caffeinate -i $PY work/t3lite/near_ref.py feats --data $D/s1,$D/s2,$D/s3,$D/b1,$D/m1,$D/u1 --out $D/near5.npz --frames 36000 > $D/near5_feats.log 2>&1
grep -q NEAR_FEATS_DONE $D/near5_feats.log || { echo "近距離の特徴が完走せず停止"; exit 1; }
caffeinate -i $PY work/t3lite/near_ref.py train --feats $D/near5.npz --out $D/near5.pt > $D/near5_train.log 2>&1; grep -E "課題外|別init" $D/near5_train.log | tail -2 | cut -c1-200
export SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
for cfg in old new; do if [ $cfg = old ]; then R=$D/dref4.pt; export NEAR=$D/near1.pt; else R=$D/dref5.pt; export NEAR=$D/near5.pt; fi
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $R --qwen-json $J --shard $k/3 --out $M/rule_${cfg}_$k.json > $M/rule_${cfg}_$k.log 2>&1 & done; wait
  [ "$(cat $M/rule_${cfg}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $cfg"; exit 1; }
  echo "規則 $cfg:"; sum $M/rule_${cfg}_*.log
done
echo PERC55_DONE

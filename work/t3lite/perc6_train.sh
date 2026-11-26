#!/bin/zsh
# ★ 11/11 補正器をホーム始まり・縁つまみの手本(h1 = gtr、hu1 = u55)で学び直す。near は選ぶ半径を 12 → 22cm(マグの縁の姿勢は物の原点から 13cm で、これまで 1 枚も入っていなかった)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/refd
until grep -q PERC6_COLLECT2_DONE work/t3lite/perc6_collect2.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "perc6_train $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
free() { df -g ~ | tail -1 | awk '{print $4}'; }
DATA=$D/s3,$D/b1,$D/m1,$D/u1,$D/h1,$D/hu1,$D/h2,$D/hu2
[ "$(free)" -ge 6 ] || { echo "ディスク不足 $(free)GB で停止"; exit 1; }
caffeinate -i $PY work/t3lite/dino_feats.py --data $DATA --out $D/dino6.npz --frames 110000 > $D/dino6.log 2>&1
grep -q DINO_FEATS_DONE $D/dino6.log || { echo "遠距離の特徴が完走せず停止"; exit 1; }
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino6.npz --out $D/dref6.pt --epochs 14 --drop .15 --abs > $D/dtrain6.log 2>&1; echo "dref6:"; grep -E "課題外|別init" $D/dtrain6.log | tail -2 | cut -c1-200
[ -f $D/dref6.pt ] || { echo "dref6 が無い → 停止"; exit 1; }
[ "$(free)" -ge 5 ] || { echo "ディスク不足 $(free)GB で停止(near の前)"; exit 1; }
caffeinate -i $PY work/t3lite/near_ref.py feats --data $DATA --out $D/near6.npz --frames 50000 --near .22 > $D/near6_feats.log 2>&1
grep -q NEAR_FEATS_DONE $D/near6_feats.log || { echo "近距離の特徴が完走せず停止"; exit 1; }
caffeinate -i $PY work/t3lite/near_ref.py train --feats $D/near6.npz --out $D/near6.pt > $D/near6_train.log 2>&1; echo "near6(雑音 1cm/0.5cm):"; grep -E "課題外|別init" $D/near6_train.log | tail -2 | cut -c1-200
caffeinate -i $PY work/t3lite/near_ref.py train --feats $D/near6.npz --out $D/near6b.pt --nh .02 --nz .025 > $D/near6b_train.log 2>&1; echo "near6b(雑音 2cm/2.5cm):"; grep -E "課題外|別init" $D/near6b_train.log | tail -2 | cut -c1-200
[ -f $D/near6.pt ] && [ -f $D/near6b.pt ] || { echo "near6 が無い → 停止"; exit 1; }
echo PERC6_TRAIN_DONE

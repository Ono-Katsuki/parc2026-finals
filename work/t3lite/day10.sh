#!/bin/zsh
# ★ 11/08 近距離補正器: 特徴 → 学習。fail-stop・ロック
set -e; cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; L=work/t2eval/.mac_busy
[ -e $L ] && { echo "busy"; exit 1; }; echo day10 > $L; trap "rm -f $L" EXIT
caffeinate -i $PY work/t3lite/near_ref.py feats --data $D/s1,$D/s2,$D/s3,$D/b1,$D/m1 --out $D/near1.npz --frames 30000 > $D/near1_feats.log 2>&1
grep -q NEAR_FEATS_DONE $D/near1_feats.log || { echo FEATS_FAIL; exit 1; }
caffeinate -i $PY work/t3lite/near_ref.py train --feats $D/near1.npz --out $D/near1.pt > $D/near1_train.log 2>&1
grep -q NEAR_REF_DONE $D/near1_train.log || { echo TRAIN_FAIL; exit 1; }
echo DAY10_DONE

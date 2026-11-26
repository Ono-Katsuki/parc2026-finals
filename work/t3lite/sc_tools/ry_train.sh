#!/bin/zsh
# ★ 11/22 回してつまむ網の学習(Mac・MPS)。ロックは絶対パス。印 RY_NET_DONE / RY_TRAIN_FAIL
cd /Users/USER/dev/PARC2026_pre || exit 1
L=/Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy
[ -e $L ] && { echo "★ ロックがある"; exit 1; }
echo "ry_train $$" > $L
DINO_DIR=work/t3sub_kzs15fdcgs/model_weights/dinov2 ./venv/bin/python work/t3lite/ry_net.py --out work/t3lite/kindd/$1.pt --top $2 --bot $3 ${=4} || echo RY_TRAIN_FAIL
/bin/rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy

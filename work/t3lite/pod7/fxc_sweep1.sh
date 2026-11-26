#!/bin/bash
# ★ 11/21 Pod 用: 切り出しの網(fx_crop.py)の設定の掃引 1。乱れを読み手の誤差の分布に寄せる(一様の割合を下げる)・半幅 3 通り・水増し。出力 out/fxc_<名>.pt・.log、印 FXC_SWEEP1_DONE
cd /root/p8 || exit 1; export DINO_DIR=$(cat /tmp/dino_path) HF_HOME=/root/hf PYTHONUNBUFFERED=1
Q=out/qv_ft24a_s2000.json,out/qv_ft24a_s3000.json
run() { n=$1; shift; python pod7/fx_crop.py --re /root/p8 --tr gt_fx_a7,gt_fx_a9 --ho gt_fx_a8ho --qv $Q --out out/fxc_$n.pt "$@" > out/fxc_$n.log 2>&1; grep -a -c FXCROP_DONE out/fxc_$n.log; }
run b14 --half 14 --sig 2.5 --pu .15 --ur .5 --epochs 80
run b10 --half 10 --sig 2.5 --pu .15 --ur .6 --epochs 80
run b20 --half 20 --sig 2.5 --pu .15 --ur .4 --epochs 80
run b14a --half 14 --sig 2.5 --pu .15 --ur .5 --epochs 80 --aug
echo FXC_SWEEP1_DONE

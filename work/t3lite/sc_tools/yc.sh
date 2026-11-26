#!/bin/bash
# yc.sh <名> <物: book|mk|fp> [追加の引数 ...]   向きの網(切り出し版)を 1 本学習。出力 /root/sim/yc_<名>.out
cd /root/sim/pre || exit 1; export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 DINO_DIR=/root/sim/w/dinov2; PY=/root/simenv/bin/python; S=work/t3lite; D=$S/yawd; n=$1; k=$2; shift 2
case $k in
  book) TR="$D/c2.npz,$D/z.npz,$D/zb.npz,$D/off_tr.npz@STUDY:5,$S/c7y_tr"; VA="$D/c_eval.npz,$D/off_eval.npz@STUDY,$D/u_eval.npz,$S/c7y_ho"; X="--re book" ;;
  mk)   TR="$D/mk_tr.npz,$D/mk_tr2.npz,$D/mk_tr3.npz,$D/mk_tr4.npz,$S/c7y_tr"; VA="$D/mk_va.npz,$D/mk_va2.npz,$D/mk_g.npz,$D/mk_u.npz,$S/c7y_ho"; X="--re moka" ;;
  fp)   TR="$D/fp_tr.npz,$D/fp_tr2.npz,$D/fp_tr3.npz,$S/c7y_tr"; VA="$D/fp_va.npz,$D/fp_w.npz,$D/fp_g.npz,$D/fp_u.npz,$S/c7y_ho"; X="--re frypan --full --ctr --half 36" ;;
esac
$PY $S/yaw_crop.py --tr $TR --val $VA --cams work/t3sub_s6q_ft23b/model_weights/cams.json $X --out $D/yc_$n.pt "$@" 2>&1 | grep -v Warning

#!/bin/bash
# ★ 11/20 12:35 向きの網 3 つ(本 yaw・モカ yawmk・フライパン fpn)を、元の学習データ + 全重ねの画 c7y_tr で学習し直す(Pod)。
#   きっかけ: 今の網(yaw1・yawmk1・fpn4)は全重ねの学習外 c7y_ho で 本 中央 59 度・フライパン 47 度/中心 8.7cm・モカ 37 度(摂動なしは 2〜4 度)。机の模様と視点のずれがそれぞれ単独で壊す。
#   yg.sh の印 YG_DONE を待ってから。検証は c7y_ho_* と摂動なしの元の物差しの両方(摂動なしを落とさないか)。
#   usage: nohup bash yr.sh > /root/sim/yr.out 2>&1 &    印 YR_DONE
cd /root/sim/pre || exit 1; export DINO_DIR=/root/sim/w/dinov2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; PY=/root/simenv/bin/python; Y=work/t3lite/yawd; R=work/t3sub_s6q_ft23b/model_weights/yaw.pt
until grep -q YG_DONE /root/sim/yg.out; do sleep 30; done
for f in book mk fp; do [ -f $Y/c7y_tr_$f.npz ] || { echo "★ 学習の画が無い $f"; exit 1; }; done
F="grep -v Warn\|Loading\|tensor.detach"
echo "== 本 yaw3"; $PY work/t3lite/yaw_net.py --tr $Y/c2.npz,$Y/z.npz,$Y/zb.npz,$Y/off_tr.npz:5,$Y/c7y_tr_book.npz --val $Y/c_eval.npz,$Y/off_eval.npz,$Y/u_eval.npz,$Y/c7y_ho_book.npz --ref $R --out $Y/yaw3.pt --epochs 200 --noise .03 2>&1 | $F | tail -12
echo "== モカ yawmk3"; $PY work/t3lite/yaw_net.py --tr $Y/mk_tr.npz,$Y/mk_tr2.npz,$Y/mk_tr3.npz,$Y/mk_tr4.npz,$Y/c7y_tr_mk.npz --val $Y/mk_va.npz,$Y/mk_va2.npz,$Y/mk_g.npz,$Y/mk_u.npz,$Y/c7y_ho_mk.npz --ref $R --out $Y/yawmk3.pt --epochs 200 --noise .03 2>&1 | $F | tail -12
echo "== フライパン fpn5"; $PY work/t3lite/fp_net.py --tr $Y/fp_tr.npz,$Y/fp_tr2.npz,$Y/fp_tr3.npz,$Y/c7y_tr_fp.npz --val $Y/fp_va.npz,$Y/fp_w.npz,$Y/fp_g.npz,$Y/fp_u.npz,$Y/c7y_ho_fp.npz --ref $R --out $Y/fpn5.pt --epochs 320 --noise .04 2>&1 | $F | tail -12
echo "== 物差し(新旧を同じ表で)"
$PY work/t3lite/yaw_err.py $R yaw $Y/yaw1.pt,$Y/yaw3.pt $Y/c7y_ho_book.npz,$Y/c_eval.npz,$Y/off_eval.npz 2>&1 | $F
$PY work/t3lite/yaw_err.py $R yaw $Y/yawmk1.pt,$Y/yawmk3.pt $Y/c7y_ho_mk.npz,$Y/mk_g.npz,$Y/mk_u.npz 2>&1 | $F
$PY work/t3lite/yaw_err.py $R fp $Y/fpn4.pt,$Y/fpn5.pt $Y/c7y_ho_fp.npz,$Y/fp_g.npz,$Y/fp_u.npz 2>&1 | $F
echo YR_DONE

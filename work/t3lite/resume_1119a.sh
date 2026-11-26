#!/bin/zsh
# ★ 11/19 0:05 (1) 視点の網 cam_net6(当て布ありの照明の画を足し黒い画を捨てた)を k に入れて全重ね(種 951)。k clf_3 18 と対で。
#   (2) 什器の網を入れた q と p5 を什器の課題で(素と全重ね)。印 R7_DONE。t3sub_kl6 は測定専用(zip にしない)
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q "CAMNET6_DONE" $S/cam_net6.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "r1119a $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
[ -s $S/cam_net6.pt ] || { echo "★ cam_net6.pt が無い"; exit 1; }
rm -rf work/t3sub_kl6; mkdir -p work/t3sub_kl6/model_weights; cp work/t3sub_kl/policy_server.py work/t3sub_kl/requirements.txt work/t3sub_kl6/
for f in work/t3sub_kl/model_weights/*; do if [ -L $f ]; then ln -s "$(readlink $f)" work/t3sub_kl6/model_weights/${f:t}; else cp $f work/t3sub_kl6/model_weights/; fi; done
rm -f work/t3sub_kl6/model_weights/cam.pt; ln -s $PWD/$S/cam_net6.pt work/t3sub_kl6/model_weights/cam.pt
run() {   # run <名前> <構成> <課題の分け方の前置き> <init> <全重ねなら 3> <ポート>
  P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; X="T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog"; E="$B"; [ "$5" = 3 ] && { X="T3_CAMNET=1 $X"; E="$B --cond-hard --cond-seed 951"; }
    XENV="$X" VIS_ONLY="" EXTRA="$E" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run k6_3 work/t3sub_kl6 work/t3sub/cs work/t3_gtr_init_h 3 8933
run qx_fx work/t3sub_q work/t3sub/g17_fx work/t3_fx_init 0 8935
run p5_fx work/t3sub_p5 work/t3sub/g17_fx work/t3_fx_init 0 8937
run qx_fx3 work/t3sub_q work/t3sub/g17_fx work/t3_fx_init 3 8939
run p5_fx3 work/t3sub_p5 work/t3sub/g17_fx work/t3_fx_init 3 8941
echo "$(date +%H:%M) R7_DONE"

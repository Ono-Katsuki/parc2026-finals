#!/bin/zsh
# ★ 11/19 8:25 構成 s(r + ft22v: 居間・書斎の視点つきの例で追い学習)の採否。全重ね s_3 22/60(r_3 15 と 対 10 勝 3 敗、k6_3 18 と 11 勝 7 敗)・素 s_0 55/60(k pl_b 44 と 12 勝 1 敗)。
#   (1) s に名前の表の消し込み(strip_names.py)を当てる → 以降は提出の形のコード (2) 素 gtrh 132(相手 k_gh)・u40 80(k_u40)・什器 24(r_fx 17)
#   (3) s6 = s + 視点の網 cam_net6 を全重ねで(s_3 22 と対)。印 R9_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1

until ( set -o noclobber; echo "r1119c $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <構成> <課題の分け方の前置き> <init> <全重ねなら 3> <ポート>
  P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; X="T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog"; E="$B"; [ "$5" = 3 ] && { X="T3_CAMNET=1 $X"; E="$B --cond-hard --cond-seed 951"; }
    XENV="$X" VIS_ONLY="" EXTRA="$E" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
./venv/bin/python $S/strip_names.py work/t3sub_s/policy_server.py || exit 1
run s_gh work/t3sub_s work/t3sub/g17_gh work/t3_gtr_init_h 0 8955
run s_u40 work/t3sub_s work/t3sub/g17_u40 work/t3_u55_init 0 8957
run s_fx work/t3sub_s work/t3sub/g17_fx work/t3_fx_init 0 8959
rm -rf work/t3sub_s6; cp -RP work/t3sub_s work/t3sub_s6; rm -f work/t3sub_s6/model_weights/cam.pt; ln -s $PWD/$S/cam_net6.pt work/t3sub_s6/model_weights/cam.pt
run s6_3 work/t3sub_s6 work/t3sub/cs work/t3_gtr_init_h 3 8961
echo "$(date +%H:%M) R9_DONE"

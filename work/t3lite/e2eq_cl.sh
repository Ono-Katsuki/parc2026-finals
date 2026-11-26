#!/bin/zsh
# ★ 11/18 全重ねの狙いの点の大外れ(13/60)が視点の網か Qwen の画素か: 視点の網の出力(T3_CAMLOG)と狙いの点(T3_PLOG)を同時に残す。印 CL_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q PL_DONE $S/e2eq_pl.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "cl $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; XENV="T3_CAMNET=1 T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k work/t3sub_kl work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 951"; H=work/t3_gtr_init_h
run cl_3 cs $H 8917 "$C" ""
echo "$(date +%H:%M) CL_DONE"

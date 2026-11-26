#!/bin/zsh
# ★ 11/18 22:50 kind5(掴み点の揺らし 8cm)に替えた p5 を全重ね(種 951)で。k clf_3 18・p pf_3 13 と対で。印 R6_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "r1118f $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do rm -f $PWD/$S/fxh/pg_3_$k.klog; XENV="T3_CAMNET=1 T3_KLOG=$PWD/$S/fxh/pg_3_$k.klog" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh pg_3_$k work/t3sub_p5 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8931+k)) > $S/fxh/pg_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) pg_3: $(grep -ah '合計' $S/fxh/pg_3_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) R6_DONE"

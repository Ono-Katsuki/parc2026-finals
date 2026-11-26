#!/bin/zsh
# ★ 11/18 22:15 p(名前分岐なし)を全重ね(種 951)で。k の clf_3 = 18/60 と対で比べる。視点の網は T3_CAMNET=1(提出 zip では既定 True)。印 R5_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "r1118e $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do rm -f $PWD/$S/fxh/pf_3_$k.klog; XENV="T3_CAMNET=1 T3_KLOG=$PWD/$S/fxh/pf_3_$k.klog" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh pf_3_$k work/t3sub_p work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8929+k)) > $S/fxh/pf_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) pf_3: $(grep -ah '合計' $S/fxh/pf_3_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) R5_DONE"

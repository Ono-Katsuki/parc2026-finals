#!/bin/zsh
# ★ 11/18 21:10 k の取り直し(R3_DONE)の後、p を種類の網の答えの記録つき(T3_KLOG)で gtrh 132 回。名前の表との食い違いを数える。印 R4_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q R3_DONE $S/resume_1118c.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "r1118d $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do rm -f $PWD/$S/fxh/p2_gh_$k.klog; XENV="T3_KLOG=$PWD/$S/fxh/p2_gh_$k.klog" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json" $S/e2eqx.sh p2_gh_$k work/t3sub_p work/t3sub/g17_gh_$k work/t3_gtr_init_h 2 $((8927+k)) > $S/fxh/p2_gh_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) p2_gh: $(grep -ah '合計' $S/fxh/p2_gh_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) R4_DONE"
